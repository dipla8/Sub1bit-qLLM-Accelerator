// Test wrapper: buf_reader on bram_sdp (RL = 3, as decoder_layer reads s_pre and s_post) or on a plain RAM (RL = 1).
module br_tb #(
    parameter int DEPTH = 17920,
    parameter int RL    = 3
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         we,
    input  logic [14:0]  wa,
    input  logic [63:0]  wd,
    input  logic         st_valid,
    output logic         st_ready,
    input  logic [14:0]  st_base,
    input  logic [15:0]  st_len,
    output logic         m_valid,
    input  logic         m_ready,
    output logic [63:0]  m_data,
    output logic         m_last
);
    logic        re;
    logic [14:0] ra;
    logic [63:0] q;
    if (RL == 3) begin : deep
        bram_sdp #(.W(64), .DEPTH(DEPTH)) u_ram (.clk, .we, .wa, .wd, .re, .ra, .q);
    end else begin : plain
        logic [63:0] mem [DEPTH];
        always_ff @(posedge clk) begin
            if (we) mem[wa] <= wd;
            if (re) q <= mem[ra];
        end
    end
    buf_reader #(.W(64), .AW(15), .RL(RL)) u_br (
        .clk, .rst_n, .st_valid, .st_ready, .st_base, .st_len, .re, .ra, .rq(q), .m_valid, .m_ready, .m_data, .m_last
    );
endmodule
