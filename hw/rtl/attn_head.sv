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
//          The max update sits ahead of the accumulators, so the multiply is outside the acc loop. The acc loop itself
//          (shift, then add) takes 2 cycles: a block of lanes returns every NWV = 2 cycles at the earliest, and for
//          NWV = 1 the update issues every second cycle, which is still the rate of the KV stream (NWT = 2).
//   final  R = floor(2^(LW+16) / l normalized) (restoring divider, 18 cycles per head, heads in parallel);
//          o = acc * R * 2^(ma - ml - bitlen(l) - 16) -> bf16 (RNE; flush to zero / saturate outside the normal range)
// V words wait in a FIFO for their token's score, because the score path is longer than the K-to-V distance.
//
// Throughput: the KV stream is accepted at 1 word per cycle (NWK + NWV words per token).
// Latency: the first output beat is on m_* 54 cycles (KW = 8; 55 for KW = 4) after the final KV word is accepted (asserted by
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
    parameter int SD   = 16,                  // score FIFO depth (tokens)
    parameter int VD   = 32,                  // V FIFO depth (words)
    parameter int FD   = 16                   // output FIFO depth (beats)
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
    localparam int ACCW = 40 + VW;            // |acc| < 2^(38+VW) for T <= 2^15
    localparam int RW   = 18;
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
        always_ff @(posedge clk) if (qv && qr && qh == QHW'(g)) eq[g] <= qez;
        for (genvar b = 0; b < NQB; b++) begin : bt
            always_ff @(posedge clk) if (qv && qr && qh == QHW'(g) && qs == QSW'(b)) qbuf[g][b*PL*16 +: PL*16] <= qq;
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
    // (The lane selects of this module are muxes over constant slices: an indexed part-select of the whole vector makes
    // Vivado build a barrel shifter first, which takes more memory than a small machine has.)
    localparam int KSW = (NWK > 1) ? $clog2(NWK) : 1;
    logic [511:0]      kd1;
    logic [WLK*16-1:0] kq1 [G];
    always_ff @(posedge clk) kd1 <= s_data;
    for (genvar g = 0; g < G; g++) begin : kqs
        logic [WLK*16-1:0] opt [1 << KSW];
        for (genvar k = 0; k < (1 << KSW); k++) begin : op
            assign opt[k] = qbuf[g][(k % NWK) * WLK * 16 +: WLK * 16];
        end
        always_ff @(posedge clk) kq1[g] <= opt[KSW'(wc)];      // only used for K words, wc < NWK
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

    // K4: X = P * Mk * CM, shift = eq + Ek + F - CMSH. P = Ph 2^17 + Pl: two DSPs per head with their M and P registers,
    // then one addition
    localparam int PHW = PWD - 17;
    logic                           k4av, k4bv, k4v;
    logic signed [PHW+MCW:0]        k4ha [G], k4hb [G];
    logic [17+MCW-1:0]              k4la [G], k4lb [G];
    logic signed [XB-1:0]           kx4  [G];
    logic signed [SHW-1:0]          k4sa [G], k4sb [G], ksh4 [G];
    always_ff @(posedge clk) begin
        {k4av, k4bv, k4v} <= rst_n ? {k3v, k4av, k4bv} : '0;
        for (int g = 0; g < G; g++) begin
            k4ha[g] <= (PHW + MCW + 1)'($signed(kacc[g][PWD-1:17])) * (PHW + MCW + 1)'($signed({1'b0, kmc3}));
            k4la[g] <= (17 + MCW)'(kacc[g][16:0]) * (17 + MCW)'(kmc3);
            k4hb[g] <= k4ha[g];
            k4lb[g] <= k4la[g];
            kx4[g]  <= $signed({k4hb[g][PHW+MCW-1:0], 17'd0}) + $signed(XB'(k4lb[g]));
            k4sa[g] <= SHW'(kek3) + SHW'(eq[g]) + SHW'(F - CMSH);
            k4sb[g] <= k4sa[g];
            ksh4[g] <= k4sb[g];
        end
    end

    // K5: T = RNE(X * 2^sh), clamped to TW bits.  a: |X|, shift amounts   b: both shifts   c: integer part, round-up,
    // overflow   d: +-(m + up) with one adder (-(m + up) = ~m + !up), clamp
    logic                 k5av, k5bv, k5cv, k5v;
    logic signed [TW-1:0] kt5 [G];
    always_ff @(posedge clk) {k5av, k5bv, k5cv, k5v} <= rst_n ? {k4v, k5av, k5bv, k5cv} : '0;
    for (genvar g = 0; g < G; g++) begin : k5
        logic [XB-1:0]    maga;
        logic             sga, sgb, sgc, lfa, lfb, upc, ovc;
        logic [5:0]       sla;
        logic [6:0]       sra;
        logic [XB+TW-1:0] lb, mb;
        logic [2*XB-1:0]  rb;                                      // {integer, fraction}
        logic [TW-2:0]    mc;
        logic [TW-1:0]    td;
        logic             cin;
        assign cin = sgc ^ upc;
        assign mb = lfb ? lb : (XB + TW)'(rb[2*XB-1:XB]);
        assign td = {1'b0, mc} ^ {TW{sgc}};
        always_ff @(posedge clk) begin
            maga <= kx4[g][XB-1] ? XB'(-kx4[g]) : XB'(kx4[g]);
            sga  <= kx4[g][XB-1];
            lfa  <= ksh4[g] > 0;
            sla  <= (ksh4[g] > SHW'(TW)) ? 6'(TW) : 6'(ksh4[g]);     // |X| >= 1 shifted by TW saturates anyway
            sra  <= (-ksh4[g] > SHW'(XB)) ? 7'(XB) : 7'(-ksh4[g]);   // |X| < 2^(XB-1): a shift by XB rounds to 0
            lb   <= (XB + TW)'(maga) << sla;
            rb   <= {maga, XB'(0)} >> sra;
            sgb  <= sga;
            lfb  <= lfa;
            mc   <= mb[TW-2:0];
            ovc  <= mb[XB+TW-1:TW-1] != '0;
            upc  <= !lfb && rb[XB-1] && (rb[XB-2:0] != '0 || rb[XB]);
            sgc  <= sgb;
            if (ovc || (upc && mc == '1)) kt5[g] <= {sgc, {(TW-1){!sgc}}};
            else                          kt5[g] <= td + TW'(cin);
        end
    end

    // K6: c = ceil(T / 2^F), f = c * 2^F - T
    logic                 k6v;
    logic signed [CW-1:0] kc6 [G];
    logic [F-1:0]         kf6 [G];
    always_ff @(posedge clk) begin
        k6v <= rst_n && k5v;
        for (int g = 0; g < G; g++) begin
            kf6[g] <= F'(-kt5[g]);
            kc6[g] <= CW'(kt5[g] >>> F) + CW'(kt5[g][F-1:0] != '0);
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
    logic           fire, tfirst, u0v;
    assign fire   = vf_valid && (vb != '0 || sf_valid) && st == RUN && !(NWV == 1 && u0v);
    assign vf_pop = fire;
    assign sf_pop = fire && vb == '0;

    function automatic logic [SAW-1:0] clampsh(input logic signed [CW-1:0] d, input logic [SAW-1:0] lim);
        return (d > $signed(CW'(lim))) ? lim : SAW'(d);
    endfunction

    // The V word and its flags, one register per stage: U0 U1a U1b U2a U2b U3a U3b
    localparam int US = 7;
    logic [US-1:0]        uv, unew, ufirst, ulast;
    logic [VBW-1:0]       uvb [US];
    logic [511:0]         ud  [5];
    assign u0v = uv[0];
    always_ff @(posedge clk) begin
        uv     <= rst_n ? {uv[US-2:0], fire} : '0;
        unew   <= {unew[US-2:0], fire && vb == '0};
        ufirst <= {ufirst[US-2:0], tfirst};
        ulast  <= {ulast[US-2:0], vf_last};
        uvb[0] <= vb;
        ud[0]  <= vf_d;
        for (int k = 1; k < US; k++) uvb[k] <= uvb[k-1];
        for (int k = 1; k < 5; k++) ud[k] <= ud[k-1];
    end
    wire unused_u = &{1'b0, unew[US-1:4], ufirst[US-1:6]};

    // The token's values, once per token (at its first V word)
    //   U0  c, c + Ev      U1a running maxima      U1b shift amounts      U2a e >> .., e * Mv      U2b denominator, wv
    logic signed [CW-1:0] ml [G], ma [G];
    logic [7:0]           u0_mv, u1a_mv, u1b_mv;
    logic [LW-1:0]        l [G];
    logic [WVW-1:0]       wvr [G];
    logic [SAW-1:0]       u2b_sa [G], u3a_sa [G];
    always_ff @(posedge clk) begin
        u0_mv  <= vf_mv;
        u1a_mv <= u0_mv;
        u1b_mv <= u1a_mv;
    end
    for (genvar g = 0; g < G; g++) begin : tk
        logic signed [CW-1:0] cj0, ca0, nml, nma, nl1, na1, ol1, oa1, cj1, ca1;
        logic [EBW-1:0]       e0, e1a, e1b, es2;
        logic [WVW:0]         wm2;
        logic [SAW-1:0]       sl1, swl1, sa1, swa1, sl2, sa2, swa2;
        assign nml = (ufirst[0] || cj0 > ml[g]) ? cj0 : ml[g];
        assign nma = (ufirst[0] || ca0 > ma[g]) ? ca0 : ma[g];
        always_ff @(posedge clk) begin
            cj0 <= $signed(sf_out[g*SFW + EBW +: CW]);
            ca0 <= $signed(sf_out[g*SFW + EBW +: CW]) + CW'(vf_ev);
            e0  <= sf_out[g*SFW +: EBW];
            if (uv[0] && unew[0]) begin
                ml[g] <= nml;
                ma[g] <= nma;
            end
            {nl1, na1, ol1, oa1} <= {nml, nma, ml[g], ma[g]};
            {cj1, ca1, e1a}      <= {cj0, ca0, e0};
            sl1  <= ufirst[1] ? '0 : clampsh(nl1 - ol1, SAW'(LW));
            swl1 <= clampsh(nl1 - cj1, SAW'(EBW));
            sa1  <= ufirst[1] ? '0 : clampsh(na1 - oa1, SAW'(ACCW - 1));
            swa1 <= clampsh(na1 - ca1, SAW'(WVW));
            e1b  <= e1a;
            es2  <= e1b >> swl1;
            wm2  <= (WVW + 1)'(e1b) * (WVW + 1)'(u1b_mv);
            sl2  <= sl1;
            sa2  <= sa1;
            swa2 <= swa1;
            if (uv[3] && unew[3]) begin
                l[g]      <= (ufirst[3] ? '0 : (l[g] >> sl2)) + LW'(es2);
                wvr[g]    <= WVW'(wm2 >> swa2);
                u2b_sa[g] <= sa2;
            end
            u3a_sa[g] <= u2b_sa[g];
        end
    end

    // U3a, U3b: wv * v, then acc[block] = (acc[block] >> sa) + wv * v, per lane (attn_vlane)
    logic signed [ACCW-1:0] acc [G][HD];
    for (genvar g = 0; g < G; g++) begin : pg
        for (genvar i = 0; i < WLV; i++) begin : pl
            logic [NWV*ACCW-1:0] al;
            attn_vlane #(.NWV(NWV), .VBW(VBW), .VW(VW), .WVW(WVW), .ACCW(ACCW), .SAW(SAW)) u_v (
                .clk, .wv(wvr[g]), .v(ud[4][i*VW +: VW]), .sa(u3a_sa[g]), .first(ufirst[5]), .rblk(uvb[5]),
                .we(uv[6]), .wblk(uvb[6]), .acc(al)
            );
            for (genvar b = 0; b < NWV; b++) begin : bk
                assign acc[g][b * WLV + i] = al[b*ACCW +: ACCW];
            end
        end
    end
    logic uend;                                            // the last V word reaches the accumulators
    assign uend = uv[6] && ulast[6];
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
    logic [8:0]            opv;                         // valid per output stage
    assign issue = st == OUT && (fcnt + oinf) < FCW'(FD);

    // l is final 3 stages before the accumulators: its bit length, the normalized divisor and the exponent are ready
    // when the division starts
    for (genvar g = 0; g < G; g++) begin : dv
        logic [5:0]            bl;
        logic [LW-1:0]         dnp;
        logic signed [OEW-1:0] eop;
        logic [LW+1:0]         r2, df;
        assign r2 = {rem[g], 1'b0};
        assign df = r2 - (LW + 2)'(dn[g]);
        always_ff @(posedge clk) begin
            bl  <= 6'(bitlen_l(l[g]));
            dnp <= l[g] << (6'(LW) - bl);
            eop <= OEW'(ma[g]) - OEW'(ml[g]) - OEW'($signed({1'b0, bl})) - OEW'(16);
            if (st == RUN) begin
                if (uend) begin
                    dn[g] <= dnp;
                    eo[g] <= eop;
                end
                rem[g] <= (LW + 1)'(1) << (LW - 2);
                rcp[g] <= '0;
            end else if (st == DIV) begin
                rem[g] <= df[LW+1] ? r2[LW:0] : df[LW:0];
                rcp[g] <= {rcp[g][RW-2:0], !df[LW+1]};
            end
        end
    end

    // O1: lane select, R - 1 | O2, O3: acc * R = acc * (R - 1) + acc in two DSPs per lane (R - 1 has 17 bits; acc = Ah 2^26 + Al)
    // O4: Y | O5: sign, magnitude | O6: bit length | O7: leading one to the top | O8: 8 bits + RNE decision | O9: exponent,
    // flush / saturate
    logic signed [OEW-1:0] oe [1:7];
    logic [16:0]           rm1;
    logic [PL*16-1:0]      o9;
    always_ff @(posedge clk) begin
        rm1   <= 17'(rcp[oh] - RW'(1));
        oe[1] <= eo[oh];
        for (int k = 2; k <= 7; k++) oe[k] <= oe[k-1];
    end
    for (genvar i = 0; i < PL; i++) begin : olane
        logic signed [ACCW-1:0]   a1;
        logic signed [ACCW-1:0]   opt [1 << (OHW + QSW)];
        for (genvar b = 0; b < (1 << (OHW + QSW)); b++) begin : op
            assign opt[b] = acc[(b >> QSW) % G][(b % (1 << QSW)) % NQB * PL + i];
        end
        always_ff @(posedge clk) a1 <= opt[{oh, osg}];
        attn_olane #(.ACCW(ACCW), .OEW(OEW)) u_o (.clk, .a1, .rm1, .e7(oe[7]), .y9(o9[i*16 +: 16]));
    end

    logic fifo_rdy;
    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_of (
        .clk, .rst_n, .s_valid(opv[8]), .s_ready(fifo_rdy), .s_data(o9),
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
            opv  <= {opv[7:0], issue};
            oinf <= oinf + FCW'(issue) - FCW'(opv[8]);
            case (st)
                RUN: if (uend) begin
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
            if (opv[8] && !fifo_rdy) $error("attn_head: output FIFO overflow");
            if (k7v && !sf_rdy) $error("attn_head: score FIFO overflow");
        end
    end
    wire unused_attn = &{1'b0, unused_sh, unused_sfc, unused_vfc, s_scale[15]};
endmodule

// One V lane of attn_head: the accumulators of its NWV blocks, acc[b] = (acc[b] >> sa) + wv * v.
//   cycle 0: wv, v   1: sa, first, rblk   2: we, wblk   acc changes after cycle 2
// The loop (shift, then add) takes 2 cycles: a block must not return in the next cycle.
/* verilator lint_off DECLFILENAME */
module attn_vlane #(
    parameter int NWV  = 2,
    parameter int VBW  = 1,
    parameter int VW   = 8,
    parameter int WVW  = 24,
    parameter int ACCW = 48,
    parameter int SAW  = 7
) (
    input  logic                clk,
    input  logic [WVW-1:0]      wv,
    input  logic [VW-1:0]       v,
    input  logic [SAW-1:0]      sa,
    input  logic                first,
    input  logic [VBW-1:0]      rblk,
    input  logic                we,
    input  logic [VBW-1:0]      wblk,
    output logic [NWV*ACCW-1:0] acc
);
    localparam int PRW = WVW + 1 + VW;
    logic signed [PRW-1:0]  pr1, pr;                              // the DSP's M and P registers
    logic signed [ACCW-1:0] opt [1 << VBW];
    logic signed [ACCW-1:0] old, cur, ash, nxt;
    for (genvar b = 0; b < (1 << VBW); b++) begin : op
        assign opt[b] = acc[(b % NWV)*ACCW +: ACCW];
    end
    assign old = opt[rblk];
    assign cur = old >>> sa;                                      // own statement: '0 in a ?: would make the shift
    assign nxt = ash + ACCW'(pr);                                 // unsigned (logical)
    always_ff @(posedge clk) begin
        pr1 <= PRW'($signed({1'b0, wv})) * PRW'($signed(v));
        pr  <= pr1;
        ash <= first ? '0 : cur;
    end
    for (genvar b = 0; b < NWV; b++) begin : wr
        always_ff @(posedge clk) if (we && wblk == VBW'(b)) acc[b*ACCW +: ACCW] <= nxt;
    end
endmodule

// One output lane of attn_head: y = bf16(a * (rm1 + 1) * 2^e), 8 registers (stages O2 .. O9). e7: the exponent, 6 cycles
// after a1 and rm1.
module attn_olane #(
    parameter int ACCW = 48,
    parameter int OEW  = 27
) (
    input  logic                   clk,
    input  logic signed [ACCW-1:0] a1,
    input  logic [16:0]            rm1,
    input  logic signed [OEW-1:0]  e7,
    output logic [15:0]            y9
);
    localparam int YW  = ACCW + 19;
    localparam int AHW = ACCW - 26;
    function automatic logic [6:0] bitlen_y(input logic [YW-2:0] v);
        logic [6:0] n = '0;
        for (int b = 0; b < YW - 1; b++) if (v[b]) n = 7'(b + 1);
        return n;
    endfunction
    logic signed [ACCW-1:0]   a2;
    logic signed [AHW+17:0]   mh, ph;
    logic [42:0]              ml2, pl3;
    logic signed [YW-1:0]     y4;
    logic [YW-2:0]            m5, m6, nr7;
    logic [6:0]               n6, n7;
    logic                     s5, s6, s7, s8, z8, up8;
    logic [7:0]               f8;
    logic signed [OEW+1:0]    e8, ef;
    assign ef = e8 + (OEW + 2)'(up8 && f8 == 8'hFF);
    always_ff @(posedge clk) begin
        mh  <= (AHW + 18)'($signed(a1[ACCW-1:26])) * (AHW + 18)'($signed({1'b0, rm1}));
        ml2 <= 43'(a1[25:0]) * 43'(rm1);
        a2  <= a1;
        ph  <= mh + (AHW + 18)'($signed(a2[ACCW-1:26]));
        pl3 <= ml2 + 43'(a2[25:0]);
        y4  <= YW'($signed({ph, 26'd0})) + $signed(YW'(pl3));
        s5  <= y4[YW-1];
        m5  <= y4[YW-1] ? (YW - 1)'(-y4) : (YW - 1)'(y4);
        s6  <= s5;
        m6  <= m5;
        n6  <= bitlen_y(m5);
        s7  <= s6;
        n7  <= n6;
        nr7 <= m6 << (7'(YW - 1) - n6);
        s8  <= s7;
        z8  <= n7 == '0;
        f8  <= nr7[YW-2 -: 8];
        up8 <= nr7[YW-10] && (nr7[YW-9] || nr7[YW-11:0] != '0);
        e8  <= (OEW + 2)'(e7) + (OEW + 2)'($signed({1'b0, n7})) + (OEW + 2)'(134 - 8);
        if (z8 || ef <= 0)  y9 <= 16'h0000;
        else if (ef >= 255) y9 <= {s8, 15'h7F7F};
        else                y9 <= {s8, ef[7:0], 7'(f8 + 8'(up8))};
    end
endmodule
/* verilator lint_on DECLFILENAME */
