// L5 ew_bf16: the element-wise bf16 operations between the linears, bit-exact with layer_golden:
//   OP = 0  skip_add:  y = a + b              (the skip connection h + f(h); the exact sum, rounded once)
//   OP = 1  silu_mul:  y = silu(a) * b         (SiLU(gate) * up: sigma from a 1025-entry table with linear
//                                               interpolation on 6 bits, sigma(-g) = 1 - sigma(g), 1 for |g| >= 16;
//                                               g * sigma * up exact (41 bits), rounded once)
//   s_* : PL lanes of a and b per beat (the caller joins the two streams)      m_* : PL lanes of y per beat
// The table holds sigma(k/64) and the step to the next entry side by side, so one read serves the interpolation.
// Latency: an output beat is on m_* 9 cycles (OP = 0) or 13 cycles (OP = 1) after its input beat is accepted. II = 1.
// Asserted by tb/ew_bf16.
module ew_bf16 import bf16_pkg::*; #(
    parameter int OP = 0,
    parameter int PL = 32
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               s_valid,
    output logic               s_ready,
    input  logic [PL*16-1:0]   s_a,
    input  logic [PL*16-1:0]   s_b,
    output logic               m_valid,
    input  logic               m_ready,
    output logic [PL*16-1:0]   m_y
);
    localparam int LT  = (OP == 0) ? 8 : 12;    // registers from the input to the FIFO
    localparam int FD  = (OP == 0) ? 16 : 32;
    localparam int CW  = $clog2(FD + 1);
    localparam int SGB = 24;
    localparam int SGF = 6;

    logic             issue, fifo_rdy;
    logic [LT-1:0]    v;
    logic [PL*16-1:0] a1, b1, y2;
    logic [CW-1:0]    fcnt, inflight;
    assign issue   = s_valid && s_ready;
    assign s_ready = (fcnt + inflight) < CW'(FD);

    for (genvar l = 0; l < PL; l++) begin : ln
        logic [15:0] a, b;
        rna_t        qr;
        rnb_t        qn;
        assign a = a1[l*16 +: 16];
        assign b = b1[l*16 +: 16];
        always_ff @(posedge clk) begin
            qn <= rnd_b(qr);
            y2[l*16 +: 16] <= rnd_c(qn);
        end
        if (OP == 0) begin : add
            sma_t qa;
            smb_t qb;
            smc_t qc;
            smd_t qd;
            always_ff @(posedge clk) begin
                qa <= sum_a(a[15], 16'(sig_ftz(a)), expo(a), b[15], 16'(sig_ftz(b)), expo(b));
                qb <= sum_b(qa);
                qc <= sum_c(qb);
                qd <= sum_d(qc);
                qr <= sum_r(qd);
            end
        end else begin : silu
            // {sigma((k+1)/64) - sigma(k/64), sigma(k/64)} * 2^24, k = 0 .. 1023 (layer_golden.SIG_T; tb/ew_bf16 sweeps
            // every bf16 g against it)
            logic [SGB+17:0] rom [16 << SGF];
            initial
                for (int k = 0; k < (16 << SGF); k++)
                    rom[k] = {17'($rtoi(real'(1 << SGB) / (1.0 + $exp(-real'(k + 1) / real'(1 << SGF))) + 0.5)
                                - $rtoi(real'(1 << SGB) / (1.0 + $exp(-real'(k) / real'(1 << SGF))) + 0.5)),
                              (SGB+1)'($rtoi(real'(1 << SGB) / (1.0 + $exp(-real'(k) / real'(1 << SGF))) + 0.5))};
            logic signed [XEW-1:0] sh;
            logic [16:0]           X;
            logic [15:0]           x2;
            logic [SGB+17:0]       r3, r4;
            logic [5:0]            f3, f4;
            logic [22:0]           ip;
            logic [SGB:0]          t5, sp6, sig7;
            logic [40:0]           m8, p9;
            logic [7:2]            sg, sat;             // sign of g; |g| >= 16
            logic [9:2]            so;                  // sign of y
            logic [15:0]           mm [2:7];
            logic signed [XEW-1:0] ee [2:9];
            always_comb begin                           // X = |g| * 2^12, 16 (= 2^16) at most
                sh = expo(a) + XEW'(2 * SGF);
                if (sh >= XEW'(9))      X = 17'h10000;
                else if (sh >= 0)       X = 17'(17'(sig_ftz(a)) << 4'(sh));
                else if (sh > -XEW'(8)) X = 17'(sig_ftz(a)) >> 3'(-sh);
                else                    X = '0;
            end
            assign ip = 23'(r4[SGB+17 -: 17]) * 23'(f4);
            logic [16:0] i5;
            wire unused_ip = &{1'b0, ip[5:0]};
            always_ff @(posedge clk) begin
                x2    <= X[15:0];
                r3    <= rom[x2[15:6]];                 // two registers: the block RAM's own
                f3    <= x2[5:0];
                r4    <= r3;
                f4    <= f3;
                i5    <= ip[22:6];
                t5    <= r4[SGB:0];
                sp6   <= sat[5] ? (SGB+1)'(1 << SGB) : t5 + (SGB+1)'(i5);
                sig7  <= sg[6] ? (SGB+1)'(1 << SGB) - sp6 : sp6;
                m8    <= 41'(mm[7]) * 41'(sig7);        // Mg Mu in one factor: 16 x 25 bits, one DSP; its M and P
                p9    <= m8;
                qr    <= rnd_a(so[9], MAGW'(p9), ee[9]);
                sg    <= {sg[6:2], a[15]};
                sat   <= {sat[6:2], X[16]};
                so    <= {so[8:2], a[15] ^ b[15]};
                mm[2] <= 16'(sig_ftz(a)) * 16'(sig_ftz(b));
                ee[2] <= expo(a) + expo(b) - XEW'(SGB);
                for (int k = 3; k <= 7; k++) mm[k] <= mm[k-1];
                for (int k = 3; k <= 9; k++) ee[k] <= ee[k-1];
            end
            wire unused_s = &{1'b0, sg[7], sat[7:6]};
        end
    end

    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(v[LT-1]), .s_ready(fifo_rdy), .s_data(y2),
        .m_valid, .m_ready, .m_data(m_y), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (issue) begin
            a1 <= s_a;
            b1 <= s_b;
        end
        if (!rst_n) begin
            v        <= '0;
            inflight <= '0;
        end else begin
            v        <= {v[LT-2:0], issue};
            inflight <= inflight + CW'(issue) - CW'(v[LT-1]);
        end
    end

    always_ff @(posedge clk) if (v[LT-1] && !fifo_rdy) $error("ew_bf16: output FIFO overflow");
endmodule
