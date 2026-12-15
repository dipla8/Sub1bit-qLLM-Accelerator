// L5 ew_bf16: the element-wise bf16 operations between the linears, bit-exact with layer_golden:
//   OP = 0  skip_add:  y = a + b              (the skip connection h + f(h); the exact sum, rounded once)
//   OP = 1  silu_mul:  y = silu(a) * b         (SiLU(gate) * up: sigma from a 1025-entry table with linear
//                                               interpolation on 6 bits, sigma(-g) = 1 - sigma(g), 1 for |g| >= 16;
//                                               g * sigma * up exact (41 bits), rounded once)
//   s_* : PL lanes of a and b per beat (the caller joins the two streams)      m_* : PL lanes of y per beat
// Latency: an output beat is on m_* 3 cycles after its input beat is accepted. II = 1. Asserted by tb/ew_bf16.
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
    localparam int FD  = 4;
    localparam int CW  = $clog2(FD + 1);
    localparam int SGB = 24;
    localparam int SGF = 6;

    // sigma(k / 64) * 2^24, k = 0 .. 1024 (layer_golden.SIG_T; tb/ew_bf16 sweeps every bf16 g against it)
    logic [SGB:0] sigt [(16 << SGF) + 1];
    initial
        for (int k = 0; k <= (16 << SGF); k++)
            sigt[k] = (SGB+1)'($rtoi(real'(1 << SGB) / (1.0 + $exp(-real'(k) / real'(1 << SGF))) + 0.5));

    logic             issue, v1, v2, fifo_rdy;
    logic [PL*16-1:0] a1, b1, y2;
    logic [CW-1:0]    fcnt, inflight;
    assign issue   = s_valid && s_ready;
    assign s_ready = (fcnt + inflight) < CW'(FD);

    for (genvar l = 0; l < PL; l++) begin : ln
        logic [15:0]           a, b, y;
        logic signed [XEW-1:0] sh;
        logic [16:0]           X;
        logic [9:0]            idx;
        logic [5:0]            fr;
        logic [SGB:0]          t0, t1, sp, sig;
        assign a = a1[l*16 +: 16];
        assign b = b1[l*16 +: 16];
        always_comb begin
            sh  = expo(a) + XEW'(2 * SGF);
            if (sh >= XEW'(9))      X = 17'h10000;
            else if (sh >= 0)       X = 17'(17'(sig_ftz(a)) << 4'(sh));
            else if (sh > -XEW'(8)) X = 17'(sig_ftz(a)) >> 3'(-sh);
            else                    X = '0;
            idx = X[15:6];
            fr  = X[5:0];
            t0  = sigt[11'(idx)];
            t1  = sigt[11'(idx) + 11'd1];
            sp  = X[16] ? (SGB+1)'(1 << SGB) : t0 + (SGB+1)'(((31'(t1) - 31'(t0)) * 31'(fr)) >> SGF);
            sig = a[15] ? (SGB+1)'(1 << SGB) - sp : sp;
            if (OP == 0)
                y = sum2(a[15], 16'(sig_ftz(a)), expo(a), b[15], 16'(sig_ftz(b)), expo(b));
            else
                y = rnd_bf16(a[15] ^ b[15], MAGW'(41'(33'(sig_ftz(a)) * 33'(sig)) * 41'(sig_ftz(b))),
                             expo(a) + expo(b) - XEW'(SGB));
        end
        always_ff @(posedge clk) y2[l*16 +: 16] <= y;
    end

    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(v2), .s_ready(fifo_rdy), .s_data(y2),
        .m_valid, .m_ready, .m_data(m_y), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (issue) begin
            a1 <= s_a;
            b1 <= s_b;
        end
        if (!rst_n) begin
            v1       <= 1'b0;
            v2       <= 1'b0;
            inflight <= '0;
        end else begin
            v1       <= issue;
            v2       <= v1;
            inflight <= inflight + CW'(issue) - CW'(v2);
        end
    end

    always_ff @(posedge clk) if (v2 && !fifo_rdy) $error("ew_bf16: output FIFO overflow");
endmodule
