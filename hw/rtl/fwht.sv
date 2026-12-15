// L3 fwht: fast Walsh-Hadamard transform of one head (HD = 128) + the int8 KV quantizer, bit-exact with
// layer_golden.fwht_int / fwht_bf16 / kv_quant_int.
//   s_* : one head, HD/PL beats of PL bf16. Held on the head's beats: s_kv (1 = KV mode) and s_tag (passed through)
//   stage a: in_quant (F16, s_pre = 1) -> int16 lanes qi and one exponent e
//   7 butterfly levels of the unnormalized Sylvester matrix H_u (one level per cycle, in place, exact, 23 bits)
//   m_* : bf16 mode: HD/PL beats of PL bf16 = H_u qi * 2^(e-7)   (q before attention, o after it)
//         KV mode:   HD/64 words of 64 int8 lanes (lane i at bits 8i) and m_scale, the head's bf16 scale:
//                    A = max |y|, Mk = ceil(A15 / 127) (8-bit significand), RK = ceil(2^24 / Mk) (ROM),
//                    k_i = sat127((|y_i| * RK + 2^(23+sk)) >> (24+sk)) with sign       (k and v into the cache)
//         m_tag, m_kv on every output word; m_last on the head's final word.
// H_u H_u = 128 I, so q and o carry the 2^-7 and k, v don't: q_rot . k_rot = q . k and o = H_u o_rot / 128.
// Latency: the first output word follows the head's final input beat by 19 cycles in bf16 mode (in_quant 6, its
// HD/PL beats, butterflies 7, output 2) and 21 in KV mode (+ max, + scale). II = 15 cycles per head in both modes
// (collect 4 + butterflies 7 + 4 output words, or max + scale + 2 words); the next head's stage a overlaps the
// current head. Asserted by tb/fwht.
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
    localparam int FD  = 4;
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
    typedef enum logic [2:0] {COL, BFL, AMX, SCL, OUTB, OUTK} st_t;
    st_t st;

    logic [HD*YW-1:0]     y, ny;
    logic [BW-1:0]        cb;
    logic [2:0]           lvl;
    logic signed [EW-1:0] e;
    logic                 kv;
    logic [TGW-1:0]       tag;
    logic [YW-2:0]        amax, amx_c;
    logic [7:0]           mk;
    logic signed [XEW-1:0] sk;
    logic [17:0]          rk;
    logic [15:0]          kscale;
    assign qr = st == COL;

    always_comb begin
        int h;
        h = 1 << lvl;
        for (int i = 0; i < HD; i++) begin
            logic signed [YW-1:0] a, b;
            a = y[i*YW +: YW];
            b = y[(i ^ h)*YW +: YW];
            ny[i*YW +: YW] = ((i & h) == 0) ? a + b : b - a;
        end
    end

    always_comb begin
        amx_c = '0;
        for (int i = 0; i < HD; i++) begin
            logic signed [YW-1:0] a;
            a = y[i*YW +: YW];
            if ((YW-1)'(a[YW-1] ? -a : a) > amx_c) amx_c = (YW-1)'(a[YW-1] ? -a : a);
        end
    end

    // KV scale of amax (layer_golden.kv_scale)
    logic [17:0] rktab [128];
    initial for (int m = 128; m < 256; m++) rktab[m - 128] = 18'(((1 << 24) + m - 1) / m);

    logic [4:0]            an;
    logic signed [XEW-1:0] sk0, ef0;
    logic [14:0]           a15;
    logic [8:0]            mq;
    logic [7:0]            mk0;
    always_comb begin
        an = '0;
        for (int i = 0; i < YW - 1; i++) if (amax[i]) an = 5'(i + 1);
        sk0 = XEW'(an) - XEW'(15);
        a15 = (sk0 >= 0) ? 15'(amax >> 5'(sk0)) : 15'(amax << 5'(-sk0));
        mq  = 9'((16'(a15) + 16'd126) / 16'd127);
        mk0 = (mq < 9'd256) ? mq[7:0] : 8'((mq + 9'd1) >> 1);
        if (mq >= 9'd256) sk0 = sk0 + XEW'(1);
        ef0 = sk0 + XEW'(e) + XEW'(134);
    end

    // ---------------------------------------------------------------- output words
    logic             issue, o1v, fifo_rdy;
    logic [BW-1:0]    ob;
    logic [OW-1:0]    o1;
    logic [CW-1:0]    fcnt, inflight;
    logic [511:0]     wb, wk;
    assign issue = (st == OUTB || st == OUTK) && (fcnt + inflight) < CW'(FD);

    for (genvar l = 0; l < PL; l++) begin : lb
        logic signed [YW-1:0] a;
        logic [YW-1:0]        aa;
        assign a  = y[(32'(ob) * PL + l)*YW +: YW];
        assign aa = a[YW-1] ? -a : a;
        assign wb[l*16 +: 16] = rnd_bf16(a[YW-1], MAGW'(aa), XEW'(e) - XEW'(7));
    end
    for (genvar l = 0; l < 64; l++) begin : lk
        logic signed [YW-1:0] a;
        logic [YW-1:0]        aa;
        logic [40:0]          p;
        logic [6:0]           mag;
        assign a   = y[(32'(ob) * 64 + l)*YW +: YW];
        assign aa  = a[YW-1] ? -a : a;
        assign p   = (41'(aa) * 41'(rk) + (41'd1 << 6'(XEW'(23) + sk))) >> 6'(XEW'(24) + sk);
        assign mag = (p > 41'd127) ? 7'd127 : p[6:0];
        assign wk[l*8 +: 8] = a[YW-1] ? -{1'b0, mag} : {1'b0, mag};
    end

    sync_fifo #(.W(OW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(o1v), .s_ready(fifo_rdy), .s_data(o1),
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
        if (st == AMX) amax <= amx_c;
        if (st == SCL) begin
            mk     <= mk0;
            sk     <= sk0;
            rk     <= rktab[mk0[6:0]];
            kscale <= (amax == '0) ? 16'd0 : {1'b0, ef0[7:0], mk0[6:0]};
        end
        if (issue) o1 <= {(st == OUTK) ? wk : wb, (st == OUTK) ? kscale : 16'd0, st == OUTK, tag,
                          (st == OUTK) ? (ob == BW'(NKW - 1)) : (ob == BW'(NBH - 1))};
        if (!rst_n) begin
            st       <= COL;
            sb       <= '0;
            cb       <= '0;
            lvl      <= '0;
            ob       <= '0;
            o1v      <= 1'b0;
            inflight <= '0;
        end else begin
            o1v      <= issue;
            inflight <= inflight + CW'(issue) - CW'(o1v);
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
                    if (lvl == 3'(LV - 1)) st <= kv ? AMX : OUTB;
                end
                AMX: st <= SCL;
                SCL: begin
                    ob <= '0;
                    st <= OUTK;
                end
                OUTB, OUTK: if (issue) begin
                    if (ob == ((st == OUTK) ? BW'(NKW - 1) : BW'(NBH - 1))) begin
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
        if (o1v && !fifo_rdy) $error("fwht: output FIFO overflow");
        if (s_valid && s_ready && sb == '0 && !side_rdy) $error("fwht: side FIFO overflow");
        if (qv && qr && ql && !side_v) $error("fwht: head without its mode");
        if (st == SCL && amax != '0 && (ef0 < 1 || ef0 > 254)) $error("fwht: KV scale outside the bf16 normal range");
    end
    wire unused_ok = &{1'b0, side_cnt, mk};
endmodule
