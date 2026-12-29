// U3a in_quant: FINAL PLAN stage a. Bit-exact with lowrank_golden.stage_a (hw/golden/FORMATS.md).
//
//   p_i = s_pre_i * x_i (exact: 8x8-bit significand product P_i, exponent Ep_i)
//   e_g = floor(log2 max_{i in group} |p_i|) - (XW-2), floored at e_top - DZ   (e_top = max over groups)
//   q_i = sat(RNE(P_i / 2^(e_g - Ep_i)))  with sign,  sh = e_g - e_z,  e_z = e_top - DZ
//
// Two passes over a vector of IN elements, PL elements per beat (PL = 32: one 512-bit word of bf16):
//   pass 1 accepts IN/PL beats of x and s_pre, stores {sign, P, Ep} and tracks the group / vector maxima;
//   pass 2 re-reads the store and emits IN/PL beats of XW-bit lanes, one group shift per beat, and e_z.
// GROUP = 0 means one exponent for the whole vector (F16); otherwise GROUP is a multiple of PL (F8X: 32).
// Runtime length: s_nb = beats in this vector (1 .. IN/PL, a multiple of GROUP/PL), held on all its beats; IN is the
// maximum (the store size). The layer engine runs every linear of a layer (IN = 2048 or 6144) through one instance.
// An all-zero vector gives q = 0 and an unspecified e_z (the linear's output is +0 whatever e_z is).
//
// Latency: the first output beat is on m_* 12 cycles after the vector's final input beat is accepted
// (an input register, 5 pass-1 stages, 1 exponent cycle, 4 pass-2 stages, 1 FIFO cycle). Pass 2 emits one beat per cycle while
// m_ready is high. Vector period 2 * IN/PL + 6 cycles (the passes don't overlap; the store is single). Both
// figures are asserted by tb/in_quant.
module in_quant #(
    parameter int IN    = 2048,
    parameter int PL    = 32,
    parameter int XW    = 16,
    parameter int GROUP = 0,
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int EW    = 12
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  s_valid,
    output logic                  s_ready,
    input  logic [PL*16-1:0]      s_x,
    input  logic [PL*16-1:0]      s_sp,
    input  logic [15:0]           s_nb,
    output logic                  m_valid,
    input  logic                  m_ready,
    output logic [PL*XW-1:0]      m_q,
    output logic [SHW-1:0]        m_sh,
    output logic signed [EW-1:0]  m_ez,
    output logic                  m_last
);
    localparam int NB  = IN / PL;                         // beats per vector
    localparam int BPG = (GROUP == 0) ? NB : GROUP / PL;  // beats per group
    localparam int NGR = NB / BPG;                        // groups per vector
    localparam int BW  = $clog2(NB + 1);
    localparam int GRW = (NGR > 1) ? $clog2(NGR) : 1;
    localparam int IW  = (NB > 1) ? $clog2(NB) : 1;
    localparam int FD  = 8;                               // output FIFO depth: covers the 5 cycles issue -> FIFO
    localparam int CW  = $clog2(FD + 1);
    localparam logic [XW-1:0] QMAX = XW'((1 << (XW - 1)) - 1);
    localparam int ELW = 1 + 16 + EW;                     // stored element: sign, P, Ep
    localparam int OW  = PL * XW + SHW + EW + 1;          // FIFO word: lanes, sh, e_z, last

    initial begin
        assert (IN % PL == 0) else $error("in_quant: IN must be a multiple of PL");
        assert (GROUP == 0 || (GROUP % PL == 0 && IN % GROUP == 0)) else $error("in_quant: bad GROUP");
    end

    function automatic logic [4:0] bitlen16(input logic [15:0] v);
        logic [4:0] n = '0;
        for (int i = 0; i < 16; i++) if (v[i]) n = 5'(i + 1);
        return n;
    endfunction

    // bf16 -> significand incl. hidden bit and exponent: value = (-1)^s * M * 2^E
    function automatic logic [7:0] sig8(input logic [14:0] b);
        return {b[14:7] != 8'd0, b[6:0]};
    endfunction
    function automatic logic signed [EW-1:0] exp8(input logic [7:0] ef);
        return (ef == 8'd0) ? EW'(1 - 134) : EW'($signed({1'b0, ef})) - EW'(134);
    endfunction

    typedef enum logic [1:0] {P1, DRAIN, P2} st_t;
    st_t st;

    // ---------------------------------------------------------------- pass 1
    logic          acc_in;
    logic [BW-1:0] nin, ndone, nout, nbv, nlast_in;
    assign s_ready  = (st == P1);
    assign acc_in   = s_valid && s_ready;
    assign nlast_in = ((nin == '0) ? BW'(s_nb) : nbv) - BW'(1);    // s_nb is sampled with the first beat

    // stage A: products and exponents per lane
    // (behind an input register: the products take most of a cycle, and the inputs come through FIFOs and muxes)
    logic                    vI, vA, vB, vC, vD;
    logic [BW-1:0]           bI, bA, bB, bC, bD;
    logic [PL*16-1:0]        xI, spI;
    always_ff @(posedge clk) begin
        xI  <= s_x;
        spI <= s_sp;
    end
    logic [PL-1:0]           sgA;
    logic [15:0]             PA [PL];
    logic signed [EW-1:0]    EpA [PL];

    // stage B: element word, and floor(log2 |p|) as an unsigned key {non-zero, biased log2}: a zero lane is 0, below
    // every non-zero lane, so that one maximum over keys finds both "any non-zero" and the largest exponent
    logic [PL*ELW-1:0]       stB;
    logic [EW:0]             kB [PL];

    for (genvar i = 0; i < PL; i++) begin : dec
        logic [15:0] xb, sb;
        logic signed [EW-1:0] lg;
        assign xb = xI[i*16 +: 16];
        assign sb = spI[i*16 +: 16];
        assign lg = EW'(bitlen16(PA[i])) - EW'(1) + EpA[i];
        always_ff @(posedge clk) begin
            sgA[i] <= xb[15] ^ sb[15];
            PA[i]  <= 16'(sig8(xb[14:0])) * 16'(sig8(sb[14:0]));
            EpA[i] <= exp8(xb[14:7]) + exp8(sb[14:7]);
            stB[i*ELW +: ELW] <= {sgA[i], PA[i], EpA[i]};
            kB[i]  <= (PA[i] != 16'd0) ? {1'b1, ~lg[EW-1], lg[EW-2:0]} : '0;
        end
    end

    // stages C, D: beat maximum as a tree, PL -> NQ -> 1
    localparam int NQ = (PL > 8) ? PL / 8 : 1;
    localparam int QL = PL / NQ;
    logic [EW:0] kC [NQ], mC [NQ], kD, mD;
    for (genvar q = 0; q < NQ; q++) begin : mx
        always_comb begin
            logic [EW:0] n [QL];
            for (int i = 0; i < QL; i++) n[i] = kB[q*QL+i];
            for (int w = QL / 2; w > 0; w = w / 2)
                for (int i = 0; i < w; i++) n[i] = (n[2*i] > n[2*i+1]) ? n[2*i] : n[2*i+1];
            mC[q] = n[0];
        end
    end
    always_comb begin
        logic [EW:0] n [NQ];
        n = kC;
        for (int w = NQ / 2; w > 0; w = w / 2)
            for (int i = 0; i < w; i++) n[i] = (n[2*i] > n[2*i+1]) ? n[2*i] : n[2*i+1];
        mD = n[0];
    end

    logic [PL*ELW-1:0]    store [NB];                     // one word per beat, so that it maps to RAM
    always_ff @(posedge clk) begin
        bI <= nin;
        bA <= bI;
        bB <= bA;
        bC <= bB;
        bD <= bC;
        kC <= mC;
        kD <= mD;
        if (vB) store[IW'(bB)] <= stB;
    end

    // stage E: group / vector maxima
    logic [EW:0]          gk [NGR];
    logic [EW:0]          tk;
    logic [GRW-1:0]       gD;
    logic                 firstD;
    assign gD     = GRW'(bD / BW'(BPG));
    assign firstD = (bD % BW'(BPG)) == '0;
    always_ff @(posedge clk)
        if (vD) begin
            if (firstD || kD > gk[gD])  gk[gD] <= kD;
            if (bD == '0 || kD > tk)    tk     <= kD;
        end
    function automatic logic signed [EW-1:0] klog(input logic [EW:0] k);
        return k[EW] ? {~k[EW-1], k[EW-2:0]} : '0;
    endfunction

    // ---------------------------------------------------------------- exponents of the vector
    logic signed [EW-1:0] etop, ez;
    assign ez = etop - EW'(DZ);

    // ---------------------------------------------------------------- pass 2
    logic          fifo_wr, fifo_rdy;
    logic [CW-1:0] fifo_cnt, inflight;
    logic          issue;
    assign issue = (st == P2) && ((fifo_cnt + inflight) < CW'(FD));

    // stage P: store read and the group exponent
    logic                 vP, lastP;
    logic [PL*ELW-1:0]    stP;
    logic signed [EW-1:0] egP;
    logic [GRW-1:0]       gO;
    logic [EW:0]          gkO;
    logic signed [EW-1:0] egO;
    assign gO  = GRW'(nout / BW'(BPG));
    assign gkO = gk[gO];
    assign egO = klog(gkO) - EW'(XW - 2);

    // Stages S, T, Q: q = sat(RNE(P / 2^s)), s = e_g - Ep (s <= 0: exact left shift; s > 16: 0), with the sign.
    // S: the shift; T: the shifted value and its round-up bit; Q: round, saturate, negate.
    logic                 vS, lastS, vT, lastT, vQ, lastQ;
    logic [SHW-1:0]       shS, shT, shQ;
    logic signed [EW-1:0] ezP, ezS, ezT, ezQ;             // e_z travels along: the next vector may already be in pass 1
    logic [PL*XW-1:0]     qQ;

    always_ff @(posedge clk) begin
        stP <= store[IW'(nout)];
        ezP <= ez;
        if (GROUP == 0 || !gkO[EW] || egO < ez) egP <= (GROUP == 0) ? etop : ez;
        else                                    egP <= egO;
        lastP <= nout == nbv - BW'(1);
        shS   <= SHW'(egP - ezP);
        {ezS, ezT, ezQ}       <= {ezP, ezS, ezT};
        {shT, shQ}            <= {shS, shT};
        {lastS, lastT, lastQ} <= {lastP, lastS, lastT};
    end

    for (genvar i = 0; i < PL; i++) begin : qz
        logic                 sgS, sgT, leftS, zeroS, upT;
        logic [15:0]          PS;
        logic [4:0]           kS;
        logic signed [EW-1:0] EpP, s, ns;
        logic [31:0]          rs, vT32, w;
        assign EpP = stP[i*ELW +: EW];
        assign s   = egP - EpP;
        assign ns  = EpP - egP;
        assign rs  = {PS, 16'd0} >> kS;                   // {integer part, round bit, sticky bits}
        assign w   = vT32 + 32'(upT);
        always_ff @(posedge clk) begin
            sgS   <= stP[i*ELW + ELW - 1];
            PS    <= stP[i*ELW + EW +: 16];
            leftS <= s <= 0;
            zeroS <= s > EW'(16);
            kS    <= (s > 0) ? 5'(s) : (ns > EW'(XW - 1)) ? 5'(XW - 1) : 5'(ns);
            sgT   <= sgS;
            vT32  <= leftS ? {16'd0, PS} << kS : zeroS ? '0 : {16'd0, rs[31:16]};
            upT   <= !leftS && !zeroS && rs[15] && (rs[16] || rs[14:0] != 15'd0);
            if (w[31:XW-1] != '0) qQ[i*XW +: XW] <= sgT ? -QMAX : QMAX;
            else                  qQ[i*XW +: XW] <= sgT ? -w[XW-1:0] : w[XW-1:0];
        end
    end

    assign fifo_wr = vQ;
    sync_fifo #(.W(OW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n,
        .s_valid(fifo_wr), .s_ready(fifo_rdy), .s_data({qQ, shQ, ezQ, lastQ}),
        .m_valid, .m_ready, .m_data({m_q, m_sh, m_ez, m_last}), .count(fifo_cnt)
    );

    // ---------------------------------------------------------------- control
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st       <= P1;
            nin      <= '0;
            ndone    <= '0;
            nout     <= '0;
            {vI, vA, vB, vC, vD} <= '0;
            {vP, vS, vT, vQ} <= '0;
            inflight <= '0;
        end else begin
            {vI, vA, vB, vC, vD} <= {acc_in, vI, vA, vB, vC};
            {vP, vS, vT, vQ} <= {issue, vP, vS, vT};
            if (acc_in) begin
                if (nin == '0) nbv <= BW'(s_nb);
                nin <= (nin == nlast_in) ? '0 : nin + BW'(1);
                if (nin == nlast_in) st <= DRAIN;
            end
            if (vD) ndone <= ndone + BW'(1);
            if (st == DRAIN && ndone == nbv) begin          // last store write and maxima are in
                st    <= P2;
                etop  <= klog(tk) - EW'(XW - 2);
                ndone <= '0;
            end
            if (issue) begin
                nout <= (nout == nbv - BW'(1)) ? '0 : nout + BW'(1);
                if (nout == nbv - BW'(1)) st <= P1;
            end
            inflight <= inflight + CW'(issue) - CW'(fifo_wr);
        end
    end

    always_ff @(posedge clk) begin
        if (fifo_wr && !fifo_rdy) $error("in_quant: output FIFO overflow");
        if (acc_in && nin == '0 && (s_nb == 16'd0 || s_nb > 16'(NB) || (GROUP != 0 && s_nb % 16'(BPG) != 16'd0)))
            $error("in_quant: bad runtime length s_nb");
    end
endmodule
