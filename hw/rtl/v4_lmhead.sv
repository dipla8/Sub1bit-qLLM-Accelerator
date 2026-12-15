// O1 + O2 v4_lmhead: the V4 lm_head for one slice (vocab rows V0 .. V0+NV-1). Bit-exact with hw/golden/lmhead_golden.
//
//   x_* : h (the final-norm hidden state, bf16), PL per beat  -> stage a (in_quant, F16, s_pre = 1) -> x buffers
//   p_* : first pass, int4 rows (NV rows x H/128 words); p_a = the row's 8-bit scale, sampled with its final word
//         score_r = P4_r * a_r  -> streaming top-K (stream_topk)
//   c_* : the K candidate row indices, best first (to the row fetcher; with 4 slices, to the global merge first)
//   r_* : the K candidate rows as int8 (H/64 words each, any order); r_scale (bf16 row scale) and r_idx sampled
//         with each row's final word
//         value_c = P8_c * Ms_c * 2^Es_c, compared exactly (88-bit aligned compare), ties -> lower index
//   m_* : the chosen token id
// E7 (v4_sweep.py): an int4 first pass + K = 64 exact int8 rows picks the fp32 argmax on 99.0% of 512 real tokens
// (plain int8 over the whole vocab: 99.0%, the GPU's bf16 lm_head: 97.5%) while streaming half the bytes of int8.
// One token at a time: the next h is quantized as soon as it arrives, but enters the x buffers after m_* is taken.
module v4_lmhead #(
    parameter int H  = 2048,
    parameter int NV = 1024,
    parameter int V0 = 0,
    parameter int K  = 64,
    parameter int PL = 32,
    parameter int IW = 18,
    parameter int EW = 12
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                x_valid,
    output logic                x_ready,
    input  logic [PL*16-1:0]    x_h,
    input  logic                p_valid,
    output logic                p_ready,
    input  logic [511:0]        p_data,
    input  logic [7:0]          p_a,
    output logic                c_valid,
    input  logic                c_ready,
    output logic [IW-1:0]       c_idx,
    output logic                c_last,
    input  logic                r_valid,
    output logic                r_ready,
    input  logic [511:0]        r_data,
    input  logic [15:0]         r_scale,
    input  logic [IW-1:0]       r_idx,
    output logic                m_valid,
    input  logic                m_ready,
    output logic [IW-1:0]       m_idx
);
    localparam int NB   = H / PL;
    localparam int XBW  = $clog2(NB);
    localparam int NW4  = H / 128;                // words per int4 row
    localparam int NW8  = H / 64;                 // words per int8 row
    localparam int A4   = 32;                     // |P4| <= H * 7 * 32767 < 2^29
    localparam int A8   = 36;                     // |P8| <= H * 127 * 32767 < 2^34
    localparam int SW   = A4 + 8;                 // P4 * a
    localparam int PMW  = A8 + 8;                 // P8 * Ms
    localparam int CMPW = 2 * PMW;                // aligned compare width (shift capped at PMW - 1)
    localparam int PRW  = $clog2(NV + 1);
    localparam int KRW  = $clog2(K + 1);
    localparam int PWW  = $clog2(NW4);
    localparam int RWW  = $clog2(NW8);

    // ---------------------------------------------------------------- stage a -> both x buffers
    logic             qv, qr, ql, xloaded;
    logic [PL*16-1:0] qq;
    logic [XBW-1:0]   qb;
    logic             unused_sh;
    logic [EW-1:0]    unused_ez;
    in_quant #(.IN(H), .PL(PL), .XW(16), .GROUP(0), .DZ(0), .SHW(1), .EW(EW)) u_a (
        .clk, .rst_n, .s_valid(x_valid), .s_ready(x_ready), .s_x(x_h), .s_sp({PL{16'h3F80}}), .s_nb(16'(H / PL)),
        .m_valid(qv), .m_ready(qr), .m_q(qq), .m_sh(unused_sh), .m_ez(unused_ez), .m_last(ql)
    );
    assign qr = !xloaded;

    // ---------------------------------------------------------------- first pass: int4 rows -> scores -> top-K
    logic             p_done, p4_valid, p4_ready;
    logic [PRW-1:0]   prow;
    logic [PWW-1:0]   pw;
    logic signed [A4-1:0] p4;
    logic [IW+8:0]    side4;                       // {last row, a, idx}
    logic             p_in, p_rdy;
    assign p_in    = p_valid && xloaded && !p_done;
    assign p_ready = p_rdy && xloaded && !p_done;

    row_dot #(.H(H), .WW(4), .XW(16), .PL(PL), .ACCW(A4), .SBW(IW + 9)) u_p (
        .clk, .rst_n, .xw_en(qv && qr), .xw_addr(qb), .xw_data(qq),
        .s_valid(p_in), .s_ready(p_rdy), .s_data(p_data),
        .s_side({prow == PRW'(NV - 1), p_a, IW'(V0) + IW'(prow)}),
        .m_valid(p4_valid), .m_ready(p4_ready), .m_p(p4), .m_side(side4)
    );

    logic                 sv, tk_ready, sl;
    logic signed [SW-1:0] ssc;
    logic [IW-1:0]        six;
    assign p4_ready = !sv || tk_ready;
    always_ff @(posedge clk) begin
        if (!rst_n) sv <= 1'b0;
        else if (p4_valid && p4_ready) sv <= 1'b1;
        else if (tk_ready) sv <= 1'b0;
        if (p4_valid && p4_ready) begin
            ssc <= SW'(p4) * SW'($signed({1'b0, side4[IW +: 8]}));
            six <= side4[IW-1:0];
            sl  <= side4[IW+8];
        end
    end

    logic signed [SW-1:0] unused_score;
    logic                 unused_ok;
    stream_topk #(.K(K), .SW(SW), .IW(IW)) u_k (
        .clk, .rst_n, .s_valid(sv), .s_ready(tk_ready), .s_score(ssc), .s_idx(six), .s_last(sl),
        .m_valid(c_valid), .m_ready(c_ready), .m_score(unused_score), .m_idx(c_idx), .m_ok(unused_ok), .m_last(c_last)
    );

    // ---------------------------------------------------------------- rescore: int8 rows -> exact argmax
    logic             r_in, r_rdy, p8_valid, p8_ready;
    logic [KRW-1:0]   rrow;
    logic [RWW-1:0]   rw;
    logic signed [A8-1:0] p8;
    logic [IW+16:0]   side8;                       // {last row, scale, idx}
    assign r_in    = r_valid && xloaded;
    assign r_ready = r_rdy && xloaded;

    row_dot #(.H(H), .WW(8), .XW(16), .PL(PL), .ACCW(A8), .SBW(IW + 17)) u_r (
        .clk, .rst_n, .xw_en(qv && qr), .xw_addr(qb), .xw_data(qq),
        .s_valid(r_in), .s_ready(r_rdy), .s_data(r_data),
        .s_side({rrow == KRW'(K - 1), r_scale, r_idx}),
        .m_valid(p8_valid), .m_ready(p8_ready), .m_p(p8), .m_side(side8)
    );

    // value = P8 * Ms * 2^Es (sign of the scale applied)
    logic                  xv, xl;
    logic signed [PMW-1:0] xpm;
    logic signed [EW-1:0]  xe;
    logic [IW-1:0]         xi;
    logic [15:0]           rs;
    assign rs       = side8[IW +: 16];
    assign p8_ready = !m_valid;
    always_ff @(posedge clk) begin
        if (!rst_n) xv <= 1'b0;
        else        xv <= p8_valid && p8_ready;
        if (p8_valid && p8_ready) begin
            xpm <= (rs[15] ? -PMW'(p8) : PMW'(p8)) * PMW'($signed({1'b0, rs[14:7] != 8'd0, rs[6:0]}));
            xe  <= (rs[14:7] == 8'd0) ? EW'(1 - 134) : EW'($signed({1'b0, rs[14:7]})) - EW'(134);
            xi  <= side8[IW-1:0];
            xl  <= side8[IW+16];
        end
    end

    logic                  bvalid, win;
    logic signed [PMW-1:0] bpm;
    logic signed [EW-1:0]  be, de;
    logic [IW-1:0]         bi;
    logic signed [CMPW-1:0] ca, cb;
    always_comb begin
        de = xe - be;
        ca = CMPW'(xpm);
        cb = CMPW'(bpm);
        if (de >= 0) ca = ca <<< ((de > EW'(PMW - 1)) ? (PMW - 1) : 32'(de));
        else         cb = cb <<< ((-de > EW'(PMW - 1)) ? (PMW - 1) : -32'(de));
        win = !bvalid || ca > cb || (ca == cb && xi < bi);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bvalid  <= 1'b0;
            m_valid <= 1'b0;
        end else begin
            if (xv) begin
                if (win) begin
                    bpm <= xpm;
                    be  <= xe;
                    bi  <= xi;
                end
                bvalid <= !xl;
                if (xl) begin
                    m_valid <= 1'b1;
                    m_idx   <= win ? xi : bi;
                end
            end
            if (m_valid && m_ready) m_valid <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- counters and the token boundary
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            xloaded <= 1'b0;
            qb      <= '0;
            p_done  <= 1'b0;
            prow    <= '0;
            pw      <= '0;
            rrow    <= '0;
            rw      <= '0;
        end else begin
            if (qv && qr) begin
                qb <= ql ? '0 : qb + XBW'(1);
                if (ql) xloaded <= 1'b1;
            end
            if (p_in && p_ready) begin
                pw <= pw + PWW'(1);                    // NW4 is a power of two: wraps by itself
                if (pw == PWW'(NW4 - 1)) begin
                    prow <= (prow == PRW'(NV - 1)) ? '0 : prow + PRW'(1);
                    if (prow == PRW'(NV - 1)) p_done <= 1'b1;
                end
            end
            if (r_in && r_ready) begin
                rw <= rw + RWW'(1);
                if (rw == RWW'(NW8 - 1)) rrow <= (rrow == KRW'(K - 1)) ? '0 : rrow + KRW'(1);
            end
            if (m_valid && m_ready) begin             // token done: release the x buffers
                xloaded <= 1'b0;
                p_done  <= 1'b0;
            end
        end
    end
    wire unused_v4 = &{1'b0, unused_sh, unused_ez, unused_score, unused_ok};
endmodule
