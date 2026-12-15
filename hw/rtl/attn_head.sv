// L4 attn_head: decode attention for one KV head and its G query heads, in one pass over the KV cache (online
// softmax). FINAL PLAN step 2 "one-pass SoftMax". Bit-exact with hw/golden/attn_golden.py, which documents the math,
// the bounds and the KV-format study (int8 K/V by default: int4 K wrecked the output on Qwen3-1.7B).
//
//   x_* : the G query heads (bf16, after q_norm, RoPE and the FWHT), PL lanes per beat, head 0 first
//         -> stage a (in_quant F16, s_pre = 1) -> q buffer (int16 lanes + one exponent per head)
//   s_* : this head's KV cache, token by token: NWK words of K (KW-bit lanes), then NWV words of V (VW-bit lanes).
//         s_scale = the vector's bf16 scale (positive), held on all its words; s_last on the final word (a V word)
//   m_* : the G output heads (bf16, still in the rotated basis), PL lanes per beat, head 0 first
// Datapath (G heads side by side):
//   score  P = q . k (WLK multipliers + adder tree per head, summed over NWK words); X = P * Mk * CM;
//          T = RNE(X * 2^(eq + Ek + F - CMSH)) clamped to TW bits (the base-2 logit, F fraction bits);
//          c = ceil(T / 2^F), e = E2[c * 2^F - T] (a 2^F-entry table of 2^(PB - f/2^F))  -> score FIFO
//   update one V word per cycle. Running maxima ml (of c) and ma (of c + Ev) are integers, so rescaling is a shift:
//          l = (l >> (ml' - ml)) + (e >> (ml' - c));  wv = (e * Mv) >> (ma' - c - Ev);
//          acc[block] = (acc[block] >> (ma' - ma)) + wv * v      (WLV lanes per head per cycle)
//          The max update sits one stage ahead of the accumulators, so the multiply is outside the acc loop.
//   final  R = floor(2^(LW+16) / l normalized) (restoring divider, 18 cycles per head, heads in parallel);
//          o = acc * R * 2^(ma - ml - bitlen(l) - 16) -> bf16 (RNE; flush to zero / saturate outside the normal range)
// V words wait in a FIFO for their token's score, because the score path is longer than the K-to-V distance.
//
// Throughput: the KV stream is accepted at 1 word per cycle (NWK + NWV words per token).
// Latency: the first output beat is on m_* 39 cycles (KW = 8; 40 for KW = 4) after the final KV word is accepted (asserted by
// tb/attn_head), then G*HD/PL beats at 1 per cycle. One query at a time: the next query's q is quantized while the
// current one runs and loads once its last output beat has issued.
module attn_head #(
    parameter int G    = 2,
    parameter int HD   = 128,
    parameter int KW   = 8,
    parameter int VW   = 8,
    parameter int PL   = 32,
    parameter int F    = 10,
    parameter int PB   = 16,
    parameter int TW   = 32,
    parameter int LW   = 32,
    parameter int CM   = 66856,               // round(log2(e) / sqrt(HD) * 2^CMSH)
    parameter int CMSH = 19,
    parameter int EW   = 12,
    parameter int SD   = 8,                   // score FIFO depth (tokens)
    parameter int VD   = 16,                  // V FIFO depth (words)
    parameter int FD   = 8                    // output FIFO depth (beats)
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               x_valid,
    output logic               x_ready,
    input  logic [PL*16-1:0]   x_q,
    input  logic               s_valid,
    output logic               s_ready,
    input  logic [511:0]       s_data,
    input  logic [15:0]        s_scale,
    input  logic               s_last,
    output logic               m_valid,
    input  logic               m_ready,
    output logic [PL*16-1:0]   m_o
);
    localparam int WLK  = 512 / KW;           // K lanes per word
    localparam int NWK  = HD / WLK;
    localparam int WLV  = 512 / VW;           // V lanes per word
    localparam int NWV  = HD / WLV;
    localparam int NWT  = NWK + NWV;          // words per token
    localparam int NQB  = HD / PL;            // beats per head (q in, o out)
    localparam int NOB  = G * NQB;
    localparam int LGK  = $clog2(WLK);
    localparam int KDL  = LGK + 2;            // K word accepted -> tree output
    localparam int TRW  = 16 + KW + LGK;
    localparam int PWD  = 22 + KW;            // |P| < 2^(21+KW)
    localparam int MCW  = 25;                 // Mk * CM < 2^25
    localparam int XB   = PWD + MCW;
    localparam int SHW  = EW + 2;
    localparam int CW   = TW - F + 2;         // c and c + Ev
    localparam int EBW  = PB + 1;             // e in (2^(PB-1), 2^PB]
    localparam int WVW  = PB + 8;             // wv <= e * Mv < 2^(PB+8)
    localparam int PRW  = WVW + 1 + VW;
    localparam int ACCW = 40 + VW;            // |acc| < 2^(38+VW) for T <= 2^15
    localparam int RW   = 18;
    localparam int YW   = ACCW + RW + 1;
    localparam int OEW  = CW + 3;
    localparam int SAW  = 7;                  // clamped shift amounts
    localparam int WCW  = $clog2(NWT);
    localparam int VBW  = (NWV > 1) ? $clog2(NWV) : 1;
    localparam int QSW  = (NQB > 1) ? $clog2(NQB) : 1;
    localparam int QHW  = $clog2(G + 1);
    localparam int OHW  = (G > 1) ? $clog2(G) : 1;
    localparam int OBW  = $clog2(NOB + 1);
    localparam int SCW  = $clog2(SD + 1);
    localparam int FCW  = $clog2(FD + 1);
    localparam int VFW  = 1 + EW + 8 + 512;
    localparam int SFW  = CW + EBW;

    initial assert (512 % KW == 0 && 512 % VW == 0 && HD % WLK == 0 && HD % WLV == 0 && HD % PL == 0 && NWT >= 2)
        else $error("attn_head: unsupported HD / KW / VW / PL");

    function automatic logic [7:0] mant(input logic [14:0] b);          // bf16 significand incl. hidden bit
        return {b[14:7] != 8'd0, b[6:0]};
    endfunction
    function automatic logic signed [EW-1:0] expo(input logic [7:0] ef); // value = mant * 2^expo
        return (ef == 8'd0) ? EW'(1 - 134) : EW'($signed({1'b0, ef})) - EW'(134);
    endfunction

    // ================================================================ stage a -> q buffer
    logic                 qv, qr, ql, qloaded;
    logic [PL*16-1:0]     qq;
    logic                 unused_sh;
    logic signed [EW-1:0] qez;
    in_quant #(.IN(HD), .PL(PL), .XW(16), .GROUP(0), .DZ(0), .SHW(1), .EW(EW)) u_a (
        .clk, .rst_n, .s_valid(x_valid), .s_ready(x_ready), .s_x(x_q), .s_sp({PL{16'h3F80}}), .s_nb(16'(HD / PL)),
        .m_valid(qv), .m_ready(qr), .m_q(qq), .m_sh(unused_sh), .m_ez(qez), .m_last(ql)
    );
    assign qr = !qloaded;

    logic [HD*16-1:0]     qbuf [G];
    logic signed [EW-1:0] eq   [G];
    logic [QHW-1:0]       qh;
    logic [QSW-1:0]       qs;
    for (genvar g = 0; g < G; g++) begin : qbw
        always_ff @(posedge clk)
            if (qv && qr && qh == QHW'(g)) begin
                qbuf[g][32'(qs) * PL * 16 +: PL * 16] <= qq;
                eq[g] <= qez;
            end
    end

    // ================================================================ KV input
    logic           kvdone, vf_rdy, isk, acc_in, klast, sf_pop;
    logic [WCW-1:0] wc;
    logic [SCW-1:0] kin;
    assign isk     = wc < WCW'(NWK);
    assign klast   = wc == WCW'(NWK - 1);
    assign s_ready = qloaded && !kvdone && (isk ? (kin < SCW'(SD)) : vf_rdy);
    assign acc_in  = s_valid && s_ready;

    // ================================================================ score path
    // K1: the word and the matching q lanes
    int                kseg;
    logic [511:0]      kd1;
    logic [WLK*16-1:0] kq1 [G];
    always_comb kseg = isk ? int'(wc) : 0;
    always_ff @(posedge clk) begin
        kd1 <= s_data;
        for (int g = 0; g < G; g++) kq1[g] <= qbuf[g][kseg * WLK * 16 +: WLK * 16];
    end

    // K2: WLK products per head, then the adder tree
    logic signed [TRW-1:0] ktot [G];
    for (genvar g = 0; g < G; g++) begin : kdot
        logic [WLK*(16+KW)-1:0] prod;
        for (genvar l = 0; l < WLK; l++) begin : mul
            logic signed [16+KW-1:0] a, b;
            assign a = (16 + KW)'($signed(kd1[l*KW +: KW]));
            assign b = (16 + KW)'($signed(kq1[g][l*16 +: 16]));
            always_ff @(posedge clk) prod[l*(16+KW) +: 16+KW] <= a * b;
        end
        addtree_pipe #(.N(WLK), .W(16 + KW)) u_tree (.clk(clk), .in(prod), .out(ktot[g]));
    end

    logic [KDL-1:0] kvp, klp;
    logic [14:0]    ksc [KDL];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            kvp <= '0;
            klp <= '0;
        end else begin
            kvp <= {kvp[KDL-2:0], acc_in && isk};
            klp <= {klp[KDL-2:0], acc_in && isk && klast};
        end
        ksc[0] <= s_scale[14:0];
        for (int i = 1; i < KDL; i++) ksc[i] <= ksc[i-1];
    end

    // K3: sum over the NWK words of a token; the token's scale -> Mk * CM, Ek
    logic                  kfirst, k3v;
    logic signed [PWD-1:0] kacc [G];
    logic [MCW-1:0]        kmc3;
    logic signed [EW-1:0]  kek3;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            kfirst <= 1'b1;
            k3v    <= 1'b0;
        end else begin
            if (kvp[KDL-1]) kfirst <= klp[KDL-1];
            k3v <= kvp[KDL-1] && klp[KDL-1];
        end
        for (int g = 0; g < G; g++)
            if (kvp[KDL-1]) kacc[g] <= (kfirst ? '0 : kacc[g]) + PWD'(ktot[g]);
        kmc3 <= MCW'(mant(ksc[KDL-1])) * MCW'(CM);
        kek3 <= expo(ksc[KDL-1][14:7]);
    end

    // K4: X = P * Mk * CM, shift = eq + Ek + F - CMSH
    logic                  k4v;
    logic signed [XB-1:0]  kx4  [G];
    logic signed [SHW-1:0] ksh4 [G];
    always_ff @(posedge clk) begin
        k4v <= rst_n && k3v;
        for (int g = 0; g < G; g++) begin
            kx4[g]  <= XB'(kacc[g]) * XB'($signed({1'b0, kmc3}));
            ksh4[g] <= SHW'(kek3) + SHW'(eq[g]) + SHW'(F - CMSH);
        end
    end

    // K5: T = RNE(X * 2^sh), clamped to TW bits
    function automatic logic signed [TW-1:0] to_t(input logic signed [XB-1:0] x, input logic signed [SHW-1:0] sh);
        logic [XB-1:0]    mag, fl, low;
        logic [XB+TW-1:0] m;
        logic             up;
        int               s;
        mag = x[XB-1] ? XB'(-x) : XB'(x);
        if (sh > 0) begin
            s = (sh > SHW'(TW)) ? TW : int'(sh);              // mag >= 1 shifted by TW saturates anyway
            m = (XB + TW)'(mag) << s;
        end else begin
            s = (-int'(sh) > XB) ? XB : -int'(sh);            // |x| < 2^(XB-1): a shift by XB rounds to 0
            if (s == 0) begin
                m = (XB + TW)'(mag);
            end else begin
                fl  = mag >> s;
                low = mag & ((XB'(1) << (s - 1)) - XB'(1));
                up  = mag[s-1] && (low != '0 || fl[0]);
                m   = (XB + TW)'(fl) + (XB + TW)'(up);
            end
        end
        if (x[XB-1]) return (m >= (XB + TW)'(1) << (TW - 1)) ? {1'b1, {(TW-1){1'b0}}} : TW'(-m);
        else         return (m >= (XB + TW)'(1) << (TW - 1)) ? {1'b0, {(TW-1){1'b1}}} : TW'(m);
    endfunction

    logic                 k5v;
    logic signed [TW-1:0] kt5 [G];
    always_ff @(posedge clk) begin
        k5v <= rst_n && k4v;
        for (int g = 0; g < G; g++) kt5[g] <= to_t(kx4[g], ksh4[g]);
    end

    // K6: c = ceil(T / 2^F), f = c * 2^F - T
    logic                 k6v;
    logic signed [CW-1:0] kc6 [G];
    logic [F-1:0]         kf6 [G];
    always_ff @(posedge clk) begin
        k6v <= rst_n && k5v;
        for (int g = 0; g < G; g++) begin
            logic [F-1:0]       f;
            logic signed [TW:0] tf;
            f  = F'(-kt5[g]);
            tf = (TW + 1)'(kt5[g]) + $signed({{(TW + 1 - F){1'b0}}, f});
            kf6[g] <= f;
            kc6[g] <= CW'(tf >>> F);
        end
    end

    // K7: e = E2[f] (ROM, registered read) -> score FIFO
    logic [EBW-1:0] e2tab [1 << F];
    initial
        for (int f = 0; f < (1 << F); f++)
            e2tab[f] = EBW'($rtoi(2.0 ** (real'(PB) - real'(f) / real'(1 << F)) + 0.5));

    logic           k7v;
    logic [SFW-1:0] sf_in [G];
    always_ff @(posedge clk) begin
        k7v <= rst_n && k6v;
        for (int g = 0; g < G; g++) sf_in[g] <= {kc6[g], e2tab[kf6[g]]};
    end

    logic [G*SFW-1:0] sf_data, sf_out;
    logic             sf_valid, sf_rdy;
    logic [SCW-1:0]   unused_sfc;
    always_comb for (int g = 0; g < G; g++) sf_data[g*SFW +: SFW] = sf_in[g];
    sync_fifo #(.W(G * SFW), .DEPTH(SD)) u_sf (
        .clk, .rst_n, .s_valid(k7v), .s_ready(sf_rdy), .s_data(sf_data),
        .m_valid(sf_valid), .m_ready(sf_pop), .m_data(sf_out), .count(unused_sfc)
    );

    // V words wait here for their token's score
    logic                 vf_valid, vf_pop, vf_last;
    logic [VFW-1:0]       vf_out;
    logic [$clog2(VD+1)-1:0] unused_vfc;
    logic signed [EW-1:0] vf_ev;
    logic [7:0]           vf_mv;
    logic [511:0]         vf_d;
    sync_fifo #(.W(VFW), .DEPTH(VD)) u_vf (
        .clk, .rst_n, .s_valid(acc_in && !isk), .s_ready(vf_rdy),
        .s_data({s_last, expo(s_scale[14:7]), mant(s_scale[14:0]), s_data}),
        .m_valid(vf_valid), .m_ready(vf_pop), .m_data(vf_out), .count(unused_vfc)
    );
    assign {vf_last, vf_ev, vf_mv, vf_d} = vf_out;

    // ================================================================ update (online softmax)
    typedef enum logic [1:0] {RUN, DIV, OUT} st_t;
    st_t            st;
    logic [VBW-1:0] vb;
    logic           fire, tfirst;
    assign fire   = vf_valid && (vb != '0 || sf_valid) && st == RUN;
    assign vf_pop = fire;
    assign sf_pop = fire && vb == '0;

    function automatic logic [SAW-1:0] clampsh(input logic signed [CW-1:0] d, input logic [SAW-1:0] lim);
        return (d > $signed(CW'(lim))) ? lim : SAW'(d);
    endfunction

    // U1: running maxima (once per token, at its first V word) and the token's shift amounts
    logic signed [CW-1:0] ml [G], ma [G];
    logic [SAW-1:0]       u1_sl [G], u1_swl [G], u1_sa [G], u1_swa [G];
    logic [EBW-1:0]       u1_e [G];
    logic [7:0]           u1_mv;
    logic                 u1v, u1_new, u1_first, u1_last;
    logic [VBW-1:0]       u1_vb;
    logic [511:0]         u1_d;
    always_ff @(posedge clk) begin
        u1v <= rst_n && fire;
        u1_new <= fire && vb == '0;
        u1_first <= tfirst;
        u1_last <= vf_last;
        u1_vb <= vb;
        u1_d <= vf_d;
        if (fire && vb == '0) begin
            u1_mv <= vf_mv;
            for (int g = 0; g < G; g++) begin
                logic signed [CW-1:0] cj, ca, nml, nma;
                cj  = $signed(sf_out[g*SFW + EBW +: CW]);
                ca  = cj + CW'(vf_ev);
                nml = (tfirst || cj > ml[g]) ? cj : ml[g];
                nma = (tfirst || ca > ma[g]) ? ca : ma[g];
                u1_sl[g]  <= tfirst ? '0 : clampsh(nml - ml[g], SAW'(LW));
                u1_swl[g] <= clampsh(nml - cj, SAW'(EBW));
                u1_sa[g]  <= tfirst ? '0 : clampsh(nma - ma[g], SAW'(ACCW - 1));
                u1_swa[g] <= clampsh(nma - ca, SAW'(WVW));
                u1_e[g]   <= sf_out[g*SFW +: EBW];
                ml[g] <= nml;
                ma[g] <= nma;
            end
        end
    end

    // U2: denominator; the token's weight wv
    logic [LW-1:0]  l [G];
    logic [WVW-1:0] wvr [G];
    logic [SAW-1:0] u2_sa [G];
    logic           u2v, u2_first, u2_last;
    logic [VBW-1:0] u2_vb;
    logic [511:0]   u2_d;
    always_ff @(posedge clk) begin
        u2v <= rst_n && u1v;
        u2_first <= u1_first;
        u2_last <= u1_last;
        u2_vb <= u1_vb;
        u2_d <= u1_d;
        for (int g = 0; g < G; g++) begin
            u2_sa[g] <= u1_sa[g];
            if (u1v && u1_new) begin
                l[g]   <= (u1_first ? '0 : (l[g] >> u1_sl[g])) + (LW'(u1_e[g]) >> u1_swl[g]);
                wvr[g] <= (WVW'(u1_e[g]) * WVW'(u1_mv)) >> u1_swa[g];
            end
        end
    end

    // U3: wv * v for the word's WLV lanes
    logic signed [PRW-1:0] pr [G][WLV];
    logic [SAW-1:0]        u3_sa [G];
    logic               u3v, u3_first, u3_last;
    logic [VBW-1:0]     u3_vb;
    always_ff @(posedge clk) begin
        u3v <= rst_n && u2v;
        u3_first <= u2_first;
        u3_last <= u2_last;
        u3_vb <= u2_vb;
        for (int g = 0; g < G; g++) u3_sa[g] <= u2_sa[g];
    end
    for (genvar g = 0; g < G; g++) begin : pg
        for (genvar i = 0; i < WLV; i++) begin : pl
            always_ff @(posedge clk) pr[g][i] <= PRW'($signed({1'b0, wvr[g]})) * PRW'($signed(u2_d[i*VW +: VW]));
        end
    end

    // U4: acc[block] = (acc[block] >> sa) + wv * v
    logic signed [ACCW-1:0] acc [G][HD];
    logic signed [ACCW-1:0] nxt [G][WLV];
    always_comb
        for (int g = 0; g < G; g++)
            for (int i = 0; i < WLV; i++) begin
                logic signed [ACCW-1:0] cur;
                cur = acc[g][32'(u3_vb) * WLV + i] >>> u3_sa[g];      // own statement: '0 in a ?: would make the
                nxt[g][i] = (u3_first ? '0 : cur) + ACCW'(pr[g][i]);   // shift unsigned (logical)
            end
    for (genvar g = 0; g < G; g++) begin : ag
        for (genvar i = 0; i < HD; i++) begin : al
            always_ff @(posedge clk)
                if (u3v && u3_vb == VBW'(i / WLV)) acc[g][i] <= nxt[g][i % WLV];
        end
    end

    // ================================================================ final: reciprocal, output conversion
    function automatic int bitlen_l(input logic [LW-1:0] v);
        int n = 0;
        for (int i = 0; i < LW; i++) if (v[i]) n = i + 1;
        return n;
    endfunction

    logic [LW-1:0]         dn [G];
    logic [LW:0]           rem [G];
    logic [RW-1:0]         rcp [G];
    logic signed [OEW-1:0] eo [G];
    logic [4:0]            dcnt;
    logic [OBW-1:0]        ob;
    logic [OHW-1:0]        oh;
    logic [QSW-1:0]        osg;
    logic                  issue;
    logic [FCW-1:0]        fcnt, oinf;
    logic [2:0]            opv;
    assign issue = st == OUT && (fcnt + oinf) < FCW'(FD);

    always_ff @(posedge clk)
        for (int g = 0; g < G; g++)
            if (st == RUN && u3v && u3_last) begin
                int b;
                b = bitlen_l(l[g]);
                dn[g]  <= l[g] << (LW - b);
                rem[g] <= (LW + 1)'(1) << (LW - 2);
                rcp[g] <= '0;
                eo[g]  <= OEW'(ma[g]) - OEW'(ml[g]) - OEW'(b) - OEW'(16);
            end else if (st == DIV) begin
                logic [LW:0] r2;
                r2 = rem[g] << 1;
                if (r2 >= (LW + 1)'(dn[g])) begin
                    rem[g] <= r2 - (LW + 1)'(dn[g]);
                    rcp[g] <= {rcp[g][RW-2:0], 1'b1};
                end else begin
                    rem[g] <= r2;
                    rcp[g] <= {rcp[g][RW-2:0], 1'b0};
                end
            end

    // O1: Y = acc * R for PL lanes | O2: sign, magnitude, bit length | O3: RNE to 8 bits, exponent, flush/saturate
    function automatic int bitlen_y(input logic [YW-2:0] v);
        int n = 0;
        for (int i = 0; i < YW - 1; i++) if (v[i]) n = i + 1;
        return n;
    endfunction

    logic signed [OEW-1:0] oe1, oe2;
    logic [PL*16-1:0]      o3;
    always_ff @(posedge clk) begin
        if (issue) oe1 <= eo[oh];
        oe2 <= oe1;
    end
    for (genvar i = 0; i < PL; i++) begin : olane
        logic signed [YW-1:0] y1;
        logic [YW-2:0]        m2;
        logic                 s2;
        logic [6:0]           n2;
        logic [15:0]          b3;
        always_ff @(posedge clk) begin
            if (issue) y1 <= YW'(acc[oh][32'(osg) * PL + i]) * YW'($signed({1'b0, rcp[oh]}));
            s2 <= y1[YW-1];
            m2 <= y1[YW-1] ? (YW - 1)'(-y1) : (YW - 1)'(y1);
            n2 <= 7'(bitlen_y(y1[YW-1] ? (YW - 1)'(-y1) : (YW - 1)'(y1)));
        end
        always_ff @(posedge clk) begin
            int                    sh;
            logic [8:0]            m;
            logic [YW-2:0]         low;
            logic                  up, carry;
            logic signed [OEW+1:0] ef;
            sh = int'(n2) - 8;
            if (sh <= 0) begin
                m = 9'(m2 << (-sh));
            end else begin
                m   = 9'(m2 >> sh);
                low = m2 & (((YW - 1)'(1) << (sh - 1)) - (YW - 1)'(1));
                up  = m2[sh-1] && (low != '0 || m[0]);
                m   = m + 9'(up);
            end
            carry = m[8];
            if (carry) m = m >> 1;
            ef = (OEW + 2)'(sh) + (OEW + 2)'(carry) + (OEW + 2)'(oe2) + (OEW + 2)'(134);
            if (m2 == '0 || ef <= 0) b3 <= 16'h0000;
            else if (ef >= 255)      b3 <= {s2, 15'h7F7F};
            else                     b3 <= {s2, ef[7:0], m[6:0]};
        end
        assign o3[i*16 +: 16] = b3;
    end

    logic fifo_rdy;
    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_of (
        .clk, .rst_n, .s_valid(opv[2]), .s_ready(fifo_rdy), .s_data(o3),
        .m_valid, .m_ready, .m_data(m_o), .count(fcnt)
    );

    // ================================================================ control
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            qloaded <= 1'b0;
            qh      <= '0;
            qs      <= '0;
            kvdone  <= 1'b0;
            wc      <= '0;
            kin     <= '0;
            vb      <= '0;
            tfirst  <= 1'b1;
            st      <= RUN;
            dcnt    <= '0;
            ob      <= '0;
            oh      <= '0;
            osg     <= '0;
            opv     <= '0;
            oinf    <= '0;
        end else begin
            if (qv && qr) begin
                qs <= ql ? '0 : qs + QSW'(1);
                if (ql) begin
                    qh <= (qh == QHW'(G - 1)) ? '0 : qh + QHW'(1);
                    if (qh == QHW'(G - 1)) qloaded <= 1'b1;
                end
            end
            if (acc_in) begin
                wc <= (wc == WCW'(NWT - 1)) ? '0 : wc + WCW'(1);
                if (s_last) kvdone <= 1'b1;
            end
            kin <= kin + SCW'(acc_in && isk && klast) - SCW'(sf_pop);
            if (fire) begin
                vb <= (vb == VBW'(NWV - 1)) ? '0 : vb + VBW'(1);
                if (vb == VBW'(NWV - 1)) tfirst <= 1'b0;
            end
            opv  <= {opv[1:0], issue};
            oinf <= oinf + FCW'(issue) - FCW'(opv[2]);
            case (st)
                RUN: if (u3v && u3_last) begin
                    st   <= DIV;
                    dcnt <= '0;
                end
                DIV: begin
                    dcnt <= dcnt + 5'd1;
                    if (dcnt == 5'(RW - 1)) begin
                        st  <= OUT;
                        ob  <= '0;
                        oh  <= '0;
                        osg <= '0;
                    end
                end
                OUT: if (issue) begin
                    ob  <= ob + OBW'(1);
                    osg <= (osg == QSW'(NQB - 1)) ? '0 : osg + QSW'(1);
                    if (osg == QSW'(NQB - 1)) oh <= oh + OHW'(1);
                    if (ob == OBW'(NOB - 1)) begin              // the acc is free: release for the next query
                        st      <= RUN;
                        qloaded <= 1'b0;
                        kvdone  <= 1'b0;
                        tfirst  <= 1'b1;
                    end
                end
                default: st <= RUN;
            endcase
            if (opv[2] && !fifo_rdy) $error("attn_head: output FIFO overflow");
            if (k7v && !sf_rdy) $error("attn_head: score FIFO overflow");
        end
    end
    wire unused_attn = &{1'b0, unused_sh, unused_sfc, unused_vfc, s_scale[15]};
endmodule
