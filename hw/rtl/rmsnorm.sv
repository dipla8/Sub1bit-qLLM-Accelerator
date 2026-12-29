// L1 rmsnorm: y_i = bf16( x_i * w_i / sqrt(mean(x^2) + eps) ), bit-exact with layer_golden.rmsnorm.
// Used for the hidden-state norms (N = H: input_layernorm, post_attention_layernorm, the final norm) and, as a
// second instance with N = 128, for Qwen3's per-head q_norm / k_norm.
//
//   s_* : x and the norm weight w, PL bf16 each per beat, N/PL beats per vector
//   m_* : y, PL bf16 per beat
// Three passes over an on-chip copy of the vector (the sum must be complete before any output):
//   P1   store {x, w}, track Emax = the largest exponent among non-zero x (the largest exponent field: subnormals
//        count as zero, and zero has the smallest field)
//   SUM  S = sum floor(M^2 * 2^(FRN - 2(Emax - E)))       (32 lanes per cycle: square, align, adder tree, accumulator)
//   SCL  mean = S * KN * 2^(2 Emax - FRN - 32 - LGN), KN = round(2^(32+LGN) / N); + eps (aligned, floor);
//        normalized to a 32/33-bit m with an even exponent ev. KN is a power of two when N is: no multiplier. For
//        another N, S * KN needs pipelining to run at 300 MHz.
//   ISQ  r = isqrt(2^80 // m), one bit per cycle (25), without a multiplier: see below
//   OUT  y_i = rnd_bf16(x_i * w_i * r * 2^(-40 - ev/2))   one rounding per output (PyTorch rounds twice)
// Latency (N = 2048, PL = 32): the first output beat follows the final input beat by NB + 51 cycles
// (NB = N/PL: SUM NB + 8, SCL 7, ISQ 25, OUT 11); one vector at a time, the next P1 starts after the last OUT
// issue. Asserted by tb/rmsnorm.
module rmsnorm import bf16_pkg::*; #(
    parameter int N  = 2048,
    parameter int PL = 32
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               s_valid,
    output logic               s_ready,
    input  logic [PL*16-1:0]   s_x,
    input  logic [PL*16-1:0]   s_w,
    output logic               m_valid,
    input  logic               m_ready,
    output logic [PL*16-1:0]   m_y
);
    localparam int    NB    = N / PL;
    localparam int    BW    = $clog2(NB + 1);
    localparam int    IW    = (NB > 1) ? $clog2(NB) : 1;
    localparam int    LGN   = $clog2(N);
    localparam longint KN   = ((longint'(1) << (33 + LGN)) / longint'(N) + 1) / 2;
    localparam int    FRN   = 16;
    localparam int    RP    = 40;
    localparam int    EPS_M = 8796093;                 // float32(1e-6) = EPS_M * 2^EPS_E exactly
    localparam int    EPS_E = -43;
    localparam int    SBW   = 48;                      // S < N * 2^32
    localparam int    TMW   = SBW + 35;                // S * KN, KN <= 2^33
    localparam int    VW    = TMW + 1;
    localparam int    FD    = 16;                      // covers the 10 cycles issue -> FIFO
    localparam int    CW    = $clog2(FD + 1);
    localparam int    NQ    = PL / 8;                  // trees: PL -> NQ -> 1

    initial assert (N % PL == 0 && N <= 16384 && NB >= 2 && PL == 32)
        else $error("rmsnorm: N must be a multiple of PL = 32, 64 .. 16384");

    typedef enum logic [2:0] {P1, SUM, SCL, ISQ, OUT} st_t;
    st_t st;
    logic                  acc, rd, issue;
    logic [BW-1:0]         bi, ra;

    assign s_ready = st == P1;
    assign acc     = s_valid && s_ready;

    // ---------------------------------------------------------------- the vector: one write, one registered read port
    logic [32*PL-1:0]      mem [NB];
    logic [32*PL-1:0]      q0, q1;                      // the block RAM's own output registers
    logic [7:0]            mx [PL], mw [PL];            // stage q2: significands (0 for zero / subnormal),
    logic [7:0]            ex [PL], ew [PL];            // exponent fields
    logic [PL-1:0]         sxw;                         // and the sign of x w
    always_ff @(posedge clk) begin
        if (acc) mem[IW'(bi)] <= {s_w, s_x};
        q0 <= mem[IW'(ra)];
        q1 <= q0;
        for (int i = 0; i < PL; i++) begin
            mx[i]  <= sig_ftz(q1[i*16 +: 16]);
            mw[i]  <= sig_ftz(q1[PL*16 + i*16 +: 16]);
            ex[i]  <= q1[i*16+7 +: 8];
            ew[i]  <= q1[PL*16 + i*16+7 +: 8];
            sxw[i] <= q1[i*16+15] ^ q1[PL*16 + i*16+15];
        end
    end

    // ---------------------------------------------------------------- P1: largest exponent field, PL -> NQ -> 1 -> vector
    logic [7:0]            eA [PL];
    logic [7:0]            eB [NQ], tB [NQ], eC, tC, emf;
    logic                  vA, vB, vC, fA, fB, fC;      // f*: first beat of the vector
    for (genvar g = 0; g < NQ; g++) begin : emx
        always_comb begin
            logic [7:0] n [8];
            for (int i = 0; i < 8; i++) n[i] = eA[g*8+i];
            for (int w = 4; w > 0; w = w / 2)
                for (int i = 0; i < w; i++) n[i] = (n[2*i] > n[2*i+1]) ? n[2*i] : n[2*i+1];
            tB[g] = n[0];
        end
    end
    always_comb begin
        tC = '0;
        for (int i = 0; i < NQ; i++) if (eB[i] > tC) tC = eB[i];
    end
    always_ff @(posedge clk) begin
        for (int i = 0; i < PL; i++) eA[i] <= s_x[i*16+7 +: 8];
        eB <= tB;
        eC <= tC;
        {fA, fB, fC} <= {bi == '0, fA, fB};
        if (vC && (fC || eC > emf)) emf <= eC;
    end

    // ---------------------------------------------------------------- SUM: aligned squares of one stored beat
    logic [6:0]            sv;                          // valid per stage: q0 q1 q2 sq term s8 s2
    logic [6:0]            sl;                          // last beat of the vector
    logic                  va, la;                      // beat sum
    logic [31:0]           sq [PL];                     // M^2 * 2^FRN. 32 bits on purpose: Verilator 5.020 shifts
                                                        // {16-bit array element, 16'd0} right with sign extension
    logic [7:0]            dE [PL];
    logic [PL-1:0]         nz;
    logic [31:0]           term [PL];
    logic [34:0]           s8 [NQ];
    logic [SBW-1:0]        bsum, S;
    for (genvar i = 0; i < PL; i++) begin : sqr
        always_ff @(posedge clk) begin
            sq[i]   <= {16'(mx[i]) * 16'(mx[i]), 16'd0};
            dE[i]   <= emf - ex[i];
            nz[i]   <= ex[i] != 8'd0;
            term[i] <= (nz[i] && dE[i] < 8'd16) ? sq[i] >> {dE[i][3:0], 1'b0} : '0;
        end
    end
    logic [34:0]           t8 [NQ];
    logic [SBW-1:0]        t1;
    always_comb begin
        for (int g = 0; g < NQ; g++) begin
            t8[g] = '0;
            for (int i = 0; i < 4; i++) t8[g] = t8[g] + (35'(term[g*8+2*i]) + 35'(term[g*8+2*i+1]));
        end
        t1 = '0;
        for (int g = 0; g < NQ; g++) t1 = t1 + SBW'(s8[g]);
    end
    assign rd = st == SUM && ra != BW'(NB);
    always_ff @(posedge clk) begin
        s8   <= t8;
        bsum <= t1;
        if (st == P1) S <= '0;
        else if (va)  S <= S + bsum;
    end
    assign va = sv[6];
    assign la = sl[6];

    // ---------------------------------------------------------------- SCL: one step per cycle
    function automatic logic [6:0] bitlen_v(input logic [VW-1:0] x);
        logic [6:0] n = '0;
        for (int i = 0; i < VW; i++) if (x[i]) n = 7'(i + 1);
        return n;
    endfunction
    logic [2:0]            sc;
    logic [TMW-1:0]        tm;
    logic [VW-1:0]         va0, vb0, v, vnrm;
    logic [6:0]            vn;
    logic [31:0]           m0;
    logic                  ge;
    logic signed [XEW-1:0] et, dp, dn, ev, e0, ebase;
    assign vnrm = v << (7'(VW) - vn);                   // leading one to the top bit
    wire unused_v = &{1'b0, vnrm[VW-33:0]};

    // ---------------------------------------------------------------- ISQ: r = max{r : r^2 m <= 2^80}, high bit first
    // With q = the bits of r decided so far (bits above b), Q = (2^80 - (q 2^(b+1))^2 m) / 2^(2b+2) is an exact integer,
    // and setting bit b keeps r^2 m <= 2^80 iff D = 4Q - (4 W + m) >= 0, W = q m. Then Q' = D (else 4Q), W' = 2W + m
    // (else 2W). m >= 2^31, so r < 2^25; Q < (2q + 1) m < 2^59.
    localparam int QW = 60;
    logic [QW-1:0]         Q, W;
    logic [32:0]           mv;
    logic [24:0]           r;
    logic [4:0]            bitn;
    logic signed [QW+2:0]  D;
    assign D = $signed({1'b0, Q, 2'b00}) - $signed({1'b0, W, 2'b00}) - $signed({30'd0, mv});

    // ---------------------------------------------------------------- OUT: x w r rounded once, 7 stages after the read
    logic [9:0]            ov;                          // valid per stage: q0 q1 q2 p1 p2 p3 n4 f5 r6 o7
    logic                  fifo_rdy;
    logic [PL*16-1:0]      o7;
    logic [CW-1:0]         fcnt, inflight;
    assign issue = st == OUT && (fcnt + inflight) < CW'(FD);

    for (genvar i = 0; i < PL; i++) begin : ln
        logic [15:0]           p1;
        logic [40:0]           p2, p3, p4, nrm;
        logic [5:0]            n4;
        logic                  s1, s2, s3, s4, s5, s6, up5, z5, z6;
        logic [8:0]            e1, m6;
        logic [7:0]            f5;
        logic signed [XEW-1:0] e2, e3, e4, e5, e6;
        assign nrm = p4 << (6'd41 - n4);                // leading one to the top bit
        always_ff @(posedge clk) begin
            p1 <= 16'(mx[i]) * 16'(mw[i]);
            e1 <= 9'(ex[i]) + 9'(ew[i]);
            p2 <= 41'(p1) * 41'(r);                     // two registers: the DSP's M and P
            e2 <= XEW'($signed({1'b0, e1})) + ebase;
            p3 <= p2;
            e3 <= e2;
            p4 <= p3;
            n4 <= bitlen(MAGW'(p3));
            e4 <= e3;
            f5  <= nrm[40 -: 8];                        // 8 significant bits, round to nearest even
            up5 <= nrm[32] && (nrm[33] || nrm[31:0] != '0);
            z5  <= n4 == '0;
            e5  <= e4 + XEW'(n4);
            m6  <= 9'(f5) + 9'(up5);
            z6  <= z5;
            e6  <= e5 + XEW'(f5 == 8'hFF && up5);       // the round-up carries out
            {s1, s2, s3, s4, s5, s6} <= {sxw[i], s1, s2, s3, s4, s5};
            if (z6 || e6 <= 0)        o7[i*16 +: 16] <= 16'd0;
            else if (e6 >= XEW'(255)) o7[i*16 +: 16] <= {s6, 15'h7F7F};
            else                      o7[i*16 +: 16] <= {s6, e6[7:0], m6[6:0]};   // m6 = 256 has m6[6:0] = 0 too
        end
        wire unused_m = &{1'b0, m6[8:7]};
    end

    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(ov[9]), .s_ready(fifo_rdy), .s_data(o7),
        .m_valid, .m_ready, .m_data(m_y), .count(fcnt)
    );

    // ---------------------------------------------------------------- control
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st           <= P1;
            bi           <= '0;
            ra           <= '0;
            {vA, vB, vC} <= '0;
            sv           <= '0;
            ov           <= '0;
            inflight     <= '0;
        end else begin
            {vA, vB, vC} <= {acc, vA, vB};
            sv           <= {sv[5:0], rd};
            sl           <= {sl[5:0], ra == BW'(NB - 1)};
            ov           <= {ov[8:0], issue};
            inflight     <= inflight + CW'(issue) - CW'(ov[9]);
            case (st)
                P1: if (acc) begin
                    bi <= (bi == BW'(NB - 1)) ? '0 : bi + BW'(1);
                    if (bi == BW'(NB - 1)) st <= SUM;           // emf is final when the first beat reaches the squares
                end
                SUM: begin
                    if (rd) ra <= ra + BW'(1);
                    if (va && la) begin
                        ra <= '0;
                        sc <= '0;
                        st <= SCL;
                    end
                end
                SCL: begin
                    sc <= sc + 3'd1;
                    case (sc)
                        3'd0: begin
                            tm <= TMW'(S) * TMW'(KN);
                            et <= XEW'($signed({1'b0, emf, 1'b0})) - XEW'(2 * 134 + FRN + 32 + LGN);
                        end
                        3'd1: begin
                            ge <= et >= XEW'(EPS_E);
                            dp <= et - XEW'(EPS_E);
                            dn <= XEW'(EPS_E) - et;
                        end
                        3'd2: begin
                            va0 <= ge ? VW'(tm) : (dn >= XEW'(TMW)) ? '0 : VW'(tm) >> 7'(dn);
                            vb0 <= !ge ? VW'(EPS_M) : (dp >= XEW'(32)) ? '0 : VW'(EPS_M) >> 6'(dp);
                            ev  <= ge ? et : XEW'(EPS_E);
                        end
                        3'd3: v  <= va0 + vb0;
                        3'd4: vn <= bitlen_v(v);
                        3'd5: begin
                            m0 <= vnrm[VW-1 -: 32];
                            e0 <= ev + XEW'(vn) - XEW'(32);
                        end
                        default: begin                  // even exponent; ebase: all the constants of the output exponent
                            mv    <= e0[0] ? {m0, 1'b0} : {1'b0, m0};
                            ebase <= XEW'(134 - 8 - 2 * 134 - RP) - (e0 >>> 1);
                            Q     <= QW'(1) << (2 * RP - 50);
                            W     <= '0;
                            r     <= '0;
                            bitn  <= 5'd24;
                            st    <= ISQ;
                        end
                    endcase
                end
                ISQ: begin
                    Q    <= D[QW+2] ? Q << 2 : D[QW-1:0];
                    W    <= (W << 1) + (D[QW+2] ? '0 : QW'(mv));
                    r    <= {r[23:0], !D[QW+2]};
                    bitn <= bitn - 5'd1;
                    if (bitn == 5'd0) st <= OUT;
                end
                OUT: if (issue) begin
                    ra <= (ra == BW'(NB - 1)) ? '0 : ra + BW'(1);
                    if (ra == BW'(NB - 1)) st <= P1;
                end
                default: st <= P1;
            endcase
        end
    end

    always_ff @(posedge clk) if (ov[9] && !fifo_rdy) $error("rmsnorm: output FIFO overflow");
endmodule
