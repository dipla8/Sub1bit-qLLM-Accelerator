// Toolchain smoke test: registered signed adder with a valid bit.
// Latency 1 cycle, II 1. Not part of the design.
module smoke_add #(
    parameter int W = 8
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                s_valid,
    input  logic signed [W-1:0] a,
    input  logic signed [W-1:0] b,
    output logic                m_valid,
    output logic signed [W:0]   sum
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            m_valid <= 1'b0;
            sum     <= '0;
        end else begin
            m_valid <= s_valid;
            sum     <= (W+1)'(a) + (W+1)'(b);
        end
    end
endmodule
