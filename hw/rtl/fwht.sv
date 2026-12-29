// L3 fwht: fast Walsh-Hadamard transform of one head (HD = 128) + the int8 KV quantizer, bit-exact with
// layer_golden.fwht_int / fwht_bf16 / kv_quant_int.
//   s_* : one head, HD/PL beats of PL bf16. Held on the head's beats: s_kv (1 = KV mode) and s_tag (passed through)
//   stage a: in_quant (F16, s_pre = 1) -> int16 lanes qi and one exponent e
//   7 butterfly levels of the unnormalized Sylvester matrix H_u (one level per cycle, exact, 23 bits). Constant geometry:
//   every level adds / subtracts neighbours (2i, 2i+1) and writes the results to (i, i+64). That rotates the lane index
//   by one bit per level, so after 7 levels every lane is back in place and no level needs a lane multiplexer.
//   m_* : bf16 mode: HD/PL beats of PL bf16 = H_u qi * 2^(e-7)   (q before attention, o after it)
//         KV mode:   HD/64 words of 64 int8 lanes (lane i at bits 8i) and m_scale, the head's bf16 scale:
//                    A = max |y|, Mk = ceil(A15 / 127) (8-bit significand), RK = ceil(2^24 / Mk) (ROM),
//                    k_i = sat127((|y_i| * RK + 2^(23+sk)) >> (24+sk)) with sign       (k and v into the cache)
//         m_tag, m_kv on every output word; m_last on the head's final word.
// H_u H_u = 128 I, so q and o carry the 2^-7 and k, v don't: q_rot . k_rot = q . k and o = H_u o_rot / 128.
// Latency: the first output word follows the head's final input beat by 29 cycles in bf16 mode (in_quant 12, its
// HD/PL beats, butterflies 7, output 6) and 40 in KV mode (+ 11 for the maximum and the scale). A head occupies the
// core for 15 cycles in bf16 mode (collect 4 + butterflies 7 + 4 output words) and 24 in KV mode (collect 4 +
// butterflies 7 + max and scale 11 + 2 words); the next head's stage a overlaps the current head. Asserted by tb/fwht.
module fwht import bf16_pkg::*; #(
    parameter int HD  = 128,
    parameter int PL  = 32,
    parameter int TGW = 8
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               s_valid,
    output logic               s_ready,
    input  logic [PL*16-1:0]   s_x,
    input  logic               s_kv,
    input  logic [TGW-1:0]     s_tag,
    output logic               m_valid,
    input  logic               m_ready,
    output logic [511:0]       m_data,
    output logic [15:0]        m_scale,
    output logic               m_kv,
    output logic [TGW-1:0]     m_tag,
    output logic               m_last
);
    localparam int NBH = HD / PL;
    localparam int NKW = HD / 64;               // KV words per head
    localparam int YW  = 23;                    // |y| <= 128 * 32767 < 2^22
    localparam int LV  = $clog2(HD);
    localparam int EW  = 12;
    localparam int BW  = (NBH > 1) ? $clog2(NBH) : 1;
    localparam int FD  = 16;                    // covers the 6 cycles issue -> FIFO
    localparam int CW  = $clog2(FD + 1);
    localparam int OW  = 512 + 16 + 1 + TGW + 1;

    initial assert (HD == 128 && PL == 32) else $error("fwht: built for HD = 128, PL = 32");

    // ---------------------------------------------------------------- stage a + the head's mode / tag
    logic                 qv, qr, ql;
    logic [PL*16-1:0]     qq;
    logic                 unused_sh;
    logic signed [EW-1:0] qez;
    in_quant #(.IN(HD), .PL(PL), .XW(16), .GROUP(0), .DZ(0), .SHW(1), .EW(EW)) u_a (
        .clk, .rst_n, .s_valid, .s_ready, .s_x, .s_sp({PL{16'h3F80}}), .s_nb(16'(HD / PL)),
        .m_valid(qv), .m_ready(qr), .m_q(qq), .m_sh(unused_sh), .m_ez(qez), .m_last(ql)
    );

    logic [BW-1:0]  sb;
    logic           side_rdy, side_v;
    logic [TGW:0]   side_o;
    logic [2:0]     side_cnt;
    sync_fifo #(.W(TGW + 1), .DEPTH(4)) u_side (
        .clk, .rst_n, .s_valid(s_valid && s_ready && sb == '0), .s_ready(side_rdy), .s_data({s_kv, s_tag}),
        .m_valid(side_v), .m_ready(qv && qr && ql), .m_data(side_o), .count(side_cnt)
    );

    // ---------------------------------------------------------------- collect, butterflies, max, scale
    typedef enum logic [2:0] {COL, BFL, SCL, OUTB, OUTK} st_t;
    st_t st;

    logic [HD*YW-1:0]     y, ny;
    logic [BW-1:0]        cb;
    logic [2:0]           lvl;
    logic signed [EW-1:0] e;
    logic                 kv;
    logic [TGW-1:0]       tag;
    logic [15:0]          kscale;
    assign qr = st == COL;

    for (genvar i = 0; i < HD / 2; i++) begin : bf
        logic signed [YW-1:0] a, b;
        assign a = y[2*i*YW +: YW];
        assign b = y[(2*i+1)*YW +: YW];
        assign ny[i*YW +: YW]          = a + b;
        assign ny[(i + HD/2)*YW +: YW] = a - b;
    end

    // ---------------------------------------------------------------- KV scale (layer_golden.kv_scale): one step per cycle
    // while y is held:  0 |y|   1-4 max 128 -> 32 -> 8 -> 2 -> 1   5 bit length   6 A15 + 126   7, 8 / 127   9 Mk   10 RK
    localparam int SCN = 11;
    logic [3:0]            sc;
    logic [YW-2:0]         mv0 [HD], mv1 [HD/4], mv2 [HD/16], mv3 [2], amax;
    for (genvar i = 0; i < HD; i++) begin : ab
        logic signed [YW-1:0] a;
        assign a = y[i*YW +: YW];
        always_ff @(posedge clk) mv0[i] <= (YW-1)'(a[YW-1] ? -a : a);
    end
    function automatic logic [YW-2:0] max2(input logic [YW-2:0] a, input logic [YW-2:0] b);
        return (a > b) ? a : b;
    endfunction
    for (genvar i = 0; i < HD/4; i++) begin : m1
        always_ff @(posedge clk) mv1[i] <= max2(max2(mv0[4*i], mv0[4*i+1]), max2(mv0[4*i+2], mv0[4*i+3]));
    end
    for (genvar i = 0; i < HD/16; i++) begin : m2
        always_ff @(posedge clk) mv2[i] <= max2(max2(mv1[4*i], mv1[4*i+1]), max2(mv1[4*i+2], mv1[4*i+3]));
    end
    for (genvar i = 0; i < 2; i++) begin : m3
        always_ff @(posedge clk) mv3[i] <= max2(max2(mv2[4*i], mv2[4*i+1]), max2(mv2[4*i+2], mv2[4*i+3]));
    end

    logic [16:0] rktab [128];                   // RK - 1: 17 bits, so that one DSP makes |y| * (RK - 1) + |y|
    initial for (int m = 128; m < 256; m++) rktab[m - 128] = 17'(((1 << 24) + m - 1) / m - 1);

    logic [4:0]            an;
    logic [YW-2:0]         anrm;
    logic [15:0]           a126;
    logic [31:0]           dv7, dv8;            // a126 * 33027 >> 22 = a126 / 127 exactly for every a126 < 32894
    logic [8:0]            mq;
    logic [7:0]            mk;
    logic signed [XEW-1:0] sk, ef0;
    logic [16:0]           rk;
    logic [5:0]            ksh;
    logic                  unused_dv;
    assign anrm      = amax << (5'(YW - 1) - an);         // leading one to the top bit
    assign mq        = dv8[30:22];
    assign ef0       = sk + XEW'(e) + XEW'(134);
    assign unused_dv = &{1'b0, dv8[31], dv8[21:0], anrm[6:0]};
    always_ff @(posedge clk) begin
        amax <= max2(mv3[0], mv3[1]);
        an   <= '0;
        for (int i = 0; i < YW - 1; i++) if (amax[i]) an <= 5'(i + 1);
        a126 <= 16'(anrm[YW-2 -: 15]) + 16'd126;
        dv7  <= 32'(a126) * 32'd33027;
        dv8  <= dv7;
        mk   <= (mq < 9'd256) ? mq[7:0] : 8'((mq + 9'd1) >> 1);
        sk   <= XEW'(an) - XEW'(15) + XEW'(mq >= 9'd256);
        if (st == SCL && sc == 4'(SCN - 1)) begin         // held for the head's output words
            rk     <= rktab[mk[6:0]];
            ksh    <= 6'(sk + XEW'(23));
            kscale <= (amax == '0) ? 16'd0 : {1'b0, ef0[7:0], mk[6:0]};
        end
    end

    // ---------------------------------------------------------------- output words, 5 stages
    logic                 issue, fifo_rdy, lst;
    logic [BW-1:0]        ob;
    logic                 oh;                             // which half of y
    logic [4:0]           ov, okv, ol;                    // valid / mode / last per stage
    logic                 ob1;
    logic [TGW-1:0]       otag [5];
    logic signed [XEW-1:0] oe1, oe2;
    logic [CW-1:0]        fcnt, inflight;
    logic [511:0]         wb, wk;
    logic [YW-2:0]        a1 [64];
    logic [63:0]          s1;
    assign issue = (st == OUTB || st == OUTK) && (fcnt + inflight) < CW'(FD);
    assign oh    = (st == OUTK) ? ob[0] : ob[1];
    assign lst   = ob == ((st == OUTK) ? BW'(NKW - 1) : BW'(NBH - 1));

    always_ff @(posedge clk) begin
        okv     <= {okv[3:0], st == OUTK};
        ol      <= {ol[3:0], lst};
        ob1     <= ob[0];
        oe1     <= XEW'(e) - XEW'(7);
        oe2     <= oe1;
        otag[0] <= tag;
        for (int k = 1; k < 5; k++) otag[k] <= otag[k-1];
    end
    for (genvar l = 0; l < 64; l++) begin : lk            // 1: half of y, |y|   2, 3: |y| * RK   4: shift   5: round, clip
        logic signed [YW-1:0] a;
        logic [YW-2:0]        a2;
        logic [39:0]          p2, p3, sft;
        logic [30:0]          q4;
        logic [7:0]           k5;
        logic [6:0]           mag;
        logic                 s2, s3, s4;
        assign a   = y[(32'(oh) * 64 + l)*YW +: YW];
        assign sft = p3 >> ksh;                           // ksh = 23 + sk >= 8
        assign mag = (q4 >= 31'd255) ? 7'd127 : 7'((8'(q4[7:0]) + 8'd1) >> 1);
        always_ff @(posedge clk) begin
            a1[l] <= (YW-1)'(a[YW-1] ? -a : a);
            s1[l] <= a[YW-1];
            p2    <= 40'(a1[l]) * 40'(rk);
            a2    <= a1[l];
            s2    <= s1[l];
            p3    <= p2 + 40'(a2);
            s3    <= s2;
            q4    <= (sft[39:31] != '0) ? '1 : sft[30:0];
            s4    <= s3;
            k5    <= s4 ? -{1'b0, mag} : {1'b0, mag};
        end
        assign wk[l*8 +: 8] = k5;
    end
    for (genvar l = 0; l < PL; l++) begin : lb            // 2: quarter of y   3, 4, 5: round to bf16
        logic [YW-2:0] a2;
        logic          s2;
        rna_t          r3;
        rnb_t          r4;
        always_ff @(posedge clk) begin
            a2 <= ob1 ? a1[PL + l] : a1[l];
            s2 <= ob1 ? s1[PL + l] : s1[l];
            r3 <= rnd_a(s2, MAGW'(a2), oe2);
            r4 <= rnd_b(r3);
            wb[l*16 +: 16] <= rnd_c(r4);
        end
    end

    sync_fifo #(.W(OW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(ov[4]), .s_ready(fifo_rdy),
        .s_data({okv[4] ? wk : wb, okv[4] ? kscale : 16'd0, okv[4], otag[4], ol[4]}),
        .m_valid, .m_ready, .m_data({m_data, m_scale, m_kv, m_tag, m_last}), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (qv && qr) begin
            for (int l = 0; l < PL; l++)
                y[(32'(cb) * PL + l)*YW +: YW] <= YW'($signed(qq[l*16 +: 16]));
            if (ql) begin
                e   <= qez;
                kv  <= side_o[TGW];
                tag <= side_o[TGW-1:0];
            end
        end
        if (st == BFL) y <= ny;
        if (!rst_n) begin
            st       <= COL;
            sb       <= '0;
            cb       <= '0;
            lvl      <= '0;
            ob       <= '0;
            ov       <= '0;
            sc       <= '0;
            inflight <= '0;
        end else begin
            ov       <= {ov[3:0], issue};
            inflight <= inflight + CW'(issue) - CW'(ov[4]);
            if (s_valid && s_ready) sb <= (sb == BW'(NBH - 1)) ? '0 : sb + BW'(1);
            case (st)
                COL: if (qv) begin
                    cb <= ql ? '0 : cb + BW'(1);
                    if (ql) begin
                        lvl <= '0;
                        st  <= BFL;
                    end
                end
                BFL: begin
                    lvl <= lvl + 3'd1;
                    if (lvl == 3'(LV - 1)) st <= kv ? SCL : OUTB;
                end
                SCL: begin
                    sc <= (sc == 4'(SCN - 1)) ? '0 : sc + 4'd1;
                    if (sc == 4'(SCN - 1)) st <= OUTK;
                end
                OUTB, OUTK: if (issue) begin
                    if (lst) begin
                        ob <= '0;
                        st <= COL;
                    end else begin
                        ob <= ob + BW'(1);
                    end
                end
                default: st <= COL;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (ov[4] && !fifo_rdy) $error("fwht: output FIFO overflow");
        if (s_valid && s_ready && sb == '0 && !side_rdy) $error("fwht: side FIFO overflow");
        if (qv && qr && ql && !side_v) $error("fwht: head without its mode");
        if (st == SCL && sc == 4'(SCN - 1) && amax != '0 && (ef0 < 1 || ef0 > 254)) $error("fwht: KV scale outside the bf16 normal range");
    end
    wire unused_ok = &{1'b0, side_cnt, mk[7]};
endmodule
