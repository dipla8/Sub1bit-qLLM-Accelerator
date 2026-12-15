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
// Latency: the first output beat is on m_* 6 cycles after the vector's final input beat is accepted
// (2 pass-1 stages, 1 exponent cycle, 2 pass-2 stages, 1 FIFO cycle). Pass 2 emits one beat per cycle while
// m_ready is high. Vector period 2 * IN/PL + 2 cycles (the passes don't overlap; the store is single). Both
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
    localparam int FD  = 4;                               // output FIFO depth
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

    // round-to-nearest-even of P / 2^s (s <= 0: exact left shift), saturated to QMAX
    function automatic logic [XW-1:0] quant(input logic [15:0] P, input logic signed [EW-1:0] s);
        logic [31:0] v;
        logic [15:0] fl, rem, half;
        logic [4:0]  k;
        if (s <= 0) begin
            k = (s < -EW'(XW - 1)) ? 5'(XW - 1) : 5'(-s);
            v = {16'd0, P} << k;
        end else if (s > EW'(16)) begin
            v = '0;
        end else begin
            k    = 5'(s);
            fl   = P >> k;
            rem  = P & ((16'd1 << k) - 16'd1);
            half = 16'd1 << (k - 5'd1);
            v    = {16'd0, fl} + {31'd0, (rem > half) || (rem == half && fl[0])};
        end
        return (v > 32'(QMAX)) ? QMAX : v[XW-1:0];
    endfunction

    typedef enum logic [1:0] {P1, DRAIN, P2} st_t;
    st_t st;

    // ---------------------------------------------------------------- pass 1
    logic          acc_in;
    logic [BW-1:0] nin, ndone, nout, nbv, nlast_in;
    assign s_ready  = (st == P1);
    assign acc_in   = s_valid && s_ready;
    assign nlast_in = ((nin == '0) ? BW'(s_nb) : nbv) - BW'(1);    // s_nb is sampled with the first beat

    // stage B: products, exponents, log2 per lane
    logic                    vB;
    logic [BW-1:0]           bB;
    logic [PL-1:0]           sgB, nzB;
    logic [15:0]             PB [PL];
    logic signed [EW-1:0]    EpB [PL], lgB [PL];

    for (genvar i = 0; i < PL; i++) begin : dec
        logic [15:0] xb, sb, P;
        logic signed [EW-1:0] Ep;
        assign xb = s_x[i*16 +: 16];
        assign sb = s_sp[i*16 +: 16];
        assign P  = 16'(sig8(xb[14:0])) * 16'(sig8(sb[14:0]));
        assign Ep = exp8(xb[14:7]) + exp8(sb[14:7]);
        always_ff @(posedge clk) begin
            sgB[i] <= xb[15] ^ sb[15];
            nzB[i] <= P != 16'd0;
            PB[i]  <= P;
            EpB[i] <= Ep;
            lgB[i] <= EW'(bitlen16(P)) - EW'(1) + Ep;
        end
    end

    // stage C: beat maximum of log2 over non-zero lanes, store write, group / vector maxima
    logic                 bnz;
    logic signed [EW-1:0] bmax;
    always_comb begin
        bnz  = 1'b0;
        bmax = '0;
        for (int i = 0; i < PL; i++)
            if (nzB[i] && (!bnz || lgB[i] > bmax)) begin
                bnz  = 1'b1;
                bmax = lgB[i];
            end
    end

    logic [ELW-1:0]       store [NB][PL];
    logic signed [EW-1:0] gmax [NGR];
    logic                 gnz  [NGR];
    logic signed [EW-1:0] tmax;
    logic                 tnz;
    logic [GRW-1:0]       gB;
    logic                 firstB;
    assign gB     = GRW'(bB / BW'(BPG));
    assign firstB = (bB % BW'(BPG)) == '0;

    for (genvar i = 0; i < PL; i++) begin : wr
        always_ff @(posedge clk) if (vB) store[IW'(bB)][i] <= {sgB[i], PB[i], EpB[i]};
    end

    always_ff @(posedge clk) begin
        if (vB) begin
            if (firstB || (bnz && (!gnz[gB] || bmax > gmax[gB]))) begin
                gmax[gB] <= bmax;
                gnz[gB]  <= bnz;
            end
            if (bB == '0 || (bnz && (!tnz || bmax > tmax))) begin
                tmax <= bmax;
                tnz  <= bnz;
            end
        end
    end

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
    logic [ELW-1:0]       elP [PL];
    logic signed [EW-1:0] egP;
    logic [GRW-1:0]       gO;
    assign gO = GRW'(nout / BW'(BPG));

    // stage Q: quantized lanes
    logic                 vQ, lastQ;
    logic [PL*XW-1:0]     qQ;
    logic [SHW-1:0]       shQ;

    always_ff @(posedge clk) begin
        vP    <= issue;
        lastP <= nout == nbv - BW'(1);
        for (int i = 0; i < PL; i++) elP[i] <= store[IW'(nout)][i];
        if (GROUP == 0 || !gnz[gO] || gmax[gO] - EW'(XW - 2) < ez) egP <= (GROUP == 0) ? etop : ez;
        else                                                          egP <= gmax[gO] - EW'(XW - 2);
    end

    for (genvar i = 0; i < PL; i++) begin : qz
        logic [XW-1:0] mag;
        assign mag = quant(elP[i][EW +: 16], egP - $signed(elP[i][EW-1:0]));
        always_ff @(posedge clk) qQ[i*XW +: XW] <= elP[i][ELW-1] ? -mag : mag;
    end
    always_ff @(posedge clk) begin
        vQ    <= vP;
        lastQ <= lastP;
        shQ   <= SHW'(egP - ez);
    end

    assign fifo_wr = vQ;
    sync_fifo #(.W(OW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n,
        .s_valid(fifo_wr), .s_ready(fifo_rdy), .s_data({qQ, shQ, ez, lastQ}),
        .m_valid, .m_ready, .m_data({m_q, m_sh, m_ez, m_last}), .count(fifo_cnt)
    );

    // ---------------------------------------------------------------- control
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st       <= P1;
            nin      <= '0;
            ndone    <= '0;
            nout     <= '0;
            vB       <= 1'b0;
            inflight <= '0;
        end else begin
            vB <= acc_in;
            if (acc_in) begin
                bB  <= nin;
                if (nin == '0) nbv <= BW'(s_nb);
                nin <= (nin == nlast_in) ? '0 : nin + BW'(1);
                if (nin == nlast_in) st <= DRAIN;
            end
            if (vB) ndone <= ndone + BW'(1);
            if (st == DRAIN && ndone == nbv && !vB) begin   // last store write and maxima are in
                st    <= P2;
                etop  <= tmax - EW'(XW - 2);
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
