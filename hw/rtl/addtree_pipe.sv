// Pipelined adder tree: out = sum of N signed W-bit lanes (lane i = in[i*W +: W]).
// Every level is registered. N must be a power of two; N = 1 passes the lane through.
// Latency: log2(N) cycles. II = 1. No flow control: the caller tracks valid with a matching delay line.
// Output width W + log2(N), so the sum never overflows.
module addtree_pipe #(
    parameter int N = 8,
    parameter int W = 8
) (
    input  logic                          clk,
    input  logic [N*W-1:0]                in,
    output logic signed [W+$clog2(N)-1:0] out
);
    localparam int LG = $clog2(N);
    if ((1 << LG) != N) begin : g_bad_n
        $error("addtree_pipe: N must be a power of two");
    end

    for (genvar L = 0; L <= LG; L++) begin : lv
        localparam int WL = W + L;
        localparam int NL = N >> L;
        logic signed [WL-1:0] s [NL];
        if (L == 0) begin : g_in
            always_comb
                for (int i = 0; i < NL; i++) s[i] = in[i*W +: W];
        end else begin : g_add
            // generate loop, not a for loop: Verilator 5.020 can't do NBAs to arrays in loops > 64 iterations
            for (genvar i = 0; i < NL; i++) begin : ad
                always_ff @(posedge clk) s[i] <= WL'(lv[L-1].s[2*i]) + WL'(lv[L-1].s[2*i+1]);
            end
        end
    end

    assign out = lv[LG].s[0];
    if (LG == 0) begin : g_pass
        wire unused_clk = clk;    // N = 1: pure pass-through
    end
endmodule
