// Synchronous FIFO, first-word fall-through. DEPTH is a power of two, >= 2.
// m_valid, s_ready and count come straight from registers (no combinational path between the two sides).
// m_data is an asynchronous read of the storage at a registered address (LUTRAM in Vivado).
// Latency: a word written at an edge is on m_* in the next cycle.
module sync_fifo #(
    parameter int W     = 32,
    parameter int DEPTH = 16
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       s_valid,
    output logic                       s_ready,
    input  logic [W-1:0]               s_data,
    output logic                       m_valid,
    input  logic                       m_ready,
    output logic [W-1:0]               m_data,
    output logic [$clog2(DEPTH+1)-1:0] count
);
    localparam int AW = $clog2(DEPTH);
    localparam int CW = $clog2(DEPTH + 1);

    logic [W-1:0]  mem [DEPTH];
    logic [AW-1:0] wp, rp;
    logic          wr, rd;

    assign wr      = s_valid && s_ready;
    assign rd      = m_valid && m_ready;
    assign s_ready = count != CW'(DEPTH);
    assign m_valid = count != '0;
    assign m_data  = mem[rp];

    always_ff @(posedge clk) begin
        if (wr) mem[wp] <= s_data;
        if (!rst_n) begin
            wp    <= '0;
            rp    <= '0;
            count <= '0;
        end else begin
            if (wr) wp <= wp + AW'(1);
            if (rd) rp <= rp + AW'(1);
            count <= count + CW'(wr) - CW'(rd);
        end
    end
endmodule
