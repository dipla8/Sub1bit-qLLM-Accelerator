// O1 + O2 v4_lmhead: the V4 lm_head for one DDR channel's vocabulary rows V0, V0 + STEP, V0 + 2 STEP, ... (NV rows).
// lm_head puts one on every channel and picks the best of their winners. Bit-exact with hw/golden/lmhead_golden.
//
//   q_* : the quantized final-norm hidden state (stage a, in lm_head), PL lanes per beat -> x buffers
//   p_* : first pass, int4 rows (NV rows x H/128 words); p_a = the row's 8-bit scale, sampled with its final word
//         score_r = P4_r * a_r  -> streaming top-K (stream_topk)
//   c_* : the K candidate row indices (vocabulary ids), best first, to the channel's row fetcher
//   r_* : the K candidate rows as int8 (H/64 words each, any order); r_scale (bf16 row scale) and r_idx sampled
//         with each row's final word
//         value_c = P8_c * Ms_c * 2^Es_c, compared exactly (exact_max), ties -> lower index
//   m_* : the winning id and its exact value m_pm * 2^m_e
// E7 (v4_sweep.py): an int4 first pass + K = 64 exact int8 rows picks the fp32 argmax on 99.0% of 512 real tokens
// (plain int8 over the whole vocab: 99.0%, the GPU's bf16 lm_head: 97.5%) while streaming half the bytes of int8.
// One token at a time: the next q enters the x buffers after m_* is taken.
module v4_lmhead #(
    parameter int H  = 2048,
    parameter int NV = 1024,
    parameter int V0 = 0,
    parameter int STEP = 1,
    parameter int K  = 64,
    parameter int PL = 32,
    parameter int IW = 18,
    parameter int EW = 12
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                q_valid,
    output logic                q_ready,
    input  logic [PL*16-1:0]    q_data,
    input  logic                q_last,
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
    output logic [IW-1:0]       m_idx,
    output logic signed [43:0]  m_pm,
    output logic signed [EW-1:0] m_e
);
    localparam int NB   = H / PL;
    localparam int XBW  = $clog2(NB);
    localparam int NW4  = H / 128;                // words per int4 row
    localparam int NW8  = H / 64;                 // words per int8 row
    localparam int A4   = 32;                     // |P4| <= H * 7 * 32767 < 2^29
    localparam int A8   = 36;                     // |P8| <= H * 127 * 32767 < 2^34
    localparam int SW   = A4 + 8;                 // P4 * a
    localparam int PMW  = A8 + 8;                 // P8 * Ms (the width of m_pm)
    localparam int PRW  = $clog2(NV + 1);
    localparam int KRW  = $clog2(K + 1);
    localparam int PWW  = $clog2(NW4);
    localparam int RWW  = $clog2(NW8);

    initial assert (NV >= K) else $error("v4_lmhead: fewer rows than candidates");

    // ---------------------------------------------------------------- both x buffers
    logic             q_in, xloaded;
    logic [XBW-1:0]   qb;
    assign q_ready = !xloaded;
    assign q_in    = q_valid && q_ready;

    // ---------------------------------------------------------------- first pass: int4 rows -> scores -> top-K
    logic             p_done, p4_valid, p4_ready;
    logic [PRW-1:0]   prow;
    logic [PWW-1:0]   pw;
    logic [IW-1:0]    pidx;                        // vocabulary id of row prow
    logic signed [A4-1:0] p4;
    logic [IW+8:0]    side4;                       // {last row, a, idx}
    logic             p_in, p_rdy;
    assign p_in    = p_valid && xloaded && !p_done;
    assign p_ready = p_rdy && xloaded && !p_done;

    row_dot #(.H(H), .WW(4), .XW(16), .PL(PL), .ACCW(A4), .SBW(IW + 9)) u_p (
        .clk, .rst_n, .xw_en(q_in), .xw_addr(qb), .xw_data(q_data),
        .s_valid(p_in), .s_ready(p_rdy), .s_data(p_data),
        .s_side({prow == PRW'(NV - 1), p_a, pidx}),
        .m_valid(p4_valid), .m_ready(p4_ready), .m_p(p4), .m_side(side4)
    );

    // score = P4 * a in 3 registered steps (operands | product | product): the FIFO's read and the multiplier each need
    // most of a cycle. The steps move together, so a stalled stream_topk holds all of them.
    logic                 s1v, s2v, sv, tk_ready, s1l, s2l, sl, s_en;
    logic signed [A4-1:0] s1p;
    logic [7:0]           s1a;
    logic signed [SW-1:0] s2sc, ssc;
    logic [IW-1:0]        s1i, s2i, six;
    assign s_en     = !sv || tk_ready;
    assign p4_ready = s_en;
    always_ff @(posedge clk) begin
        if (!rst_n)    {s1v, s2v, sv} <= '0;
        else if (s_en) {s1v, s2v, sv} <= {p4_valid, s1v, s2v};
        if (s_en) begin
            {s1l, s1a, s1i} <= side4;
            s1p             <= p4;
            s2sc            <= SW'(s1p) * SW'($signed({1'b0, s1a}));
            {s2l, s2i}      <= {s1l, s1i};
            ssc             <= s2sc;
            {sl, six}       <= {s2l, s2i};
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
        .clk, .rst_n, .xw_en(q_in), .xw_addr(qb), .xw_data(q_data),
        .s_valid(r_in), .s_ready(r_rdy), .s_data(r_data),
        .s_side({rrow == KRW'(K - 1), r_scale, r_idx}),
        .m_valid(p8_valid), .m_ready(p8_ready), .m_p(p8), .m_side(side8)
    );

    // value = P8 * Ms * 2^Es (sign of the scale applied) -> exact argmax. Registered in 3 steps like the score above:
    // +-P8, Ms, Es | product | product
    logic                   e1v, e2v, e3v, e1l, e2l, e3l, e_en, mx_ready;
    logic [15:0]            rs;
    logic signed [A8:0]     e1p;
    logic [7:0]             e1m;
    logic signed [PMW-1:0]  e2pm, e3pm;
    logic signed [EW-1:0]   e1e, e2e, e3e;
    logic [IW-1:0]          e1i, e2i, e3i;
    assign rs       = side8[IW +: 16];
    assign e_en     = !e3v || mx_ready;
    assign p8_ready = e_en;
    always_ff @(posedge clk) begin
        if (!rst_n)    {e1v, e2v, e3v} <= '0;
        else if (e_en) {e1v, e2v, e3v} <= {p8_valid, e1v, e2v};
        if (e_en) begin
            e1p <= rs[15] ? -(A8+1)'(p8) : (A8+1)'(p8);
            e1m <= {rs[14:7] != 8'd0, rs[6:0]};
            e1e <= (rs[14:7] == 8'd0) ? EW'(1 - 134) : EW'($signed({1'b0, rs[14:7]})) - EW'(134);
            {e1l, e1i} <= {side8[IW+16], side8[IW-1:0]};
            e2pm            <= PMW'(e1p) * PMW'($signed({1'b0, e1m}));
            {e2l, e2i, e2e} <= {e1l, e1i, e1e};
            e3pm            <= e2pm;
            {e3l, e3i, e3e} <= {e2l, e2i, e2e};
        end
    end
    exact_max #(.PMW(PMW), .EW(EW), .IW(IW)) u_max (
        .clk, .rst_n, .s_valid(e3v), .s_ready(mx_ready), .s_pm(e3pm), .s_e(e3e), .s_idx(e3i), .s_last(e3l),
        .m_valid, .m_ready, .m_pm, .m_e, .m_idx
    );

    // ---------------------------------------------------------------- counters and the token boundary
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            xloaded <= 1'b0;
            qb      <= '0;
            p_done  <= 1'b0;
            prow    <= '0;
            pidx    <= IW'(V0);
            pw      <= '0;
            rrow    <= '0;
            rw      <= '0;
        end else begin
            if (q_in) begin
                qb <= q_last ? '0 : qb + XBW'(1);
                if (q_last) xloaded <= 1'b1;
            end
            if (p_in && p_ready) begin
                pw <= pw + PWW'(1);                    // NW4 is a power of two: wraps by itself
                if (pw == PWW'(NW4 - 1)) begin
                    prow <= (prow == PRW'(NV - 1)) ? '0 : prow + PRW'(1);
                    pidx <= (prow == PRW'(NV - 1)) ? IW'(V0) : pidx + IW'(STEP);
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
    wire unused_v4 = &{1'b0, unused_score, unused_ok};
endmodule
