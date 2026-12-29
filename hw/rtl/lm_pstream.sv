// O5 lm_pstream: the first-pass stream of one channel's lm_head rows (v4_lmhead p_*): NV int4 rows from DDR, once per
// generated token.
// DDR layout at BASE, groups of 64 rows: [scale word: row r's 8-bit scale a_r in byte r][64 rows x H/128 words]
// (1 + 64 * 16 = 1025 words per group for H = 2048; the scale word costs 0.1% of the stream). The last group holds
// the remaining NV % 64 rows (Qwen3-1.7B: 37,984 rows per channel = 593 groups + 32 rows) and is that much shorter.
// start (pulse) issues one burst per group; the words are parsed in order: the scale word is kept, data words go
// out with their row's scale on p_a. rd_ready follows p_ready, so the DDR return path holds the stream back.
module lm_pstream #(
    parameter int AW   = 20,
    parameter int BASE = 0,
    parameter int NV   = 1024,
    parameter int H    = 2048
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            start,
    output logic            busy,
    output logic            rq_valid,
    input  logic            rq_ready,
    output logic [AW-1:0]   rq_addr,
    output logic [15:0]     rq_len,
    input  logic            rd_valid,
    output logic            rd_ready,
    input  logic [511:0]    rd_data,
    output logic            p_valid,
    input  logic            p_ready,
    output logic [511:0]    p_data,
    output logic [7:0]      p_a
);
    localparam int RW = H / 128;                 // words per row
    localparam int GW = 1 + 64 * RW;             // words per group
    localparam int NG = (NV + 63) / 64;
    localparam int GWL = 1 + (NV - 64 * (NG - 1)) * RW;     // words of the last group
    localparam int GBW = $clog2(NG + 1);

    initial assert (GW < 65536) else $error("lm_pstream: group too long");

    logic [GBW-1:0] gq, gr;                      // groups requested / received
    logic [15:0]    wi;                          // word in the current group
    logic           endw;                        // it is the group's last
    logic [511:0]   sc;
    logic [5:0]     row;

    assign busy     = gq != GBW'(NG) || gr != GBW'(NG);
    assign rq_valid = gq != GBW'(NG);
    assign rq_len   = (gq == GBW'(NG - 1)) ? 16'(GWL) : 16'(GW);
    assign endw     = wi == ((gr == GBW'(NG - 1)) ? 16'(GWL - 1) : 16'(GW - 1));
    assign row      = 6'((32'(wi) - 1) / RW);
    assign p_valid  = rd_valid && wi != '0 && gr != GBW'(NG);
    assign rd_ready = (wi == '0) || p_ready;
    assign p_data   = rd_data;
    assign p_a      = sc[8 * 32'(row) +: 8];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gq <= GBW'(NG);
            gr <= GBW'(NG);
            wi <= '0;
        end else begin
            if (start) begin
                gq <= '0;
                gr <= '0;
                wi <= '0;
                rq_addr <= AW'(BASE);
            end else begin
                if (rq_valid && rq_ready) begin
                    gq      <= gq + GBW'(1);
                    rq_addr <= rq_addr + AW'(GW);
                end
                if (rd_valid && rd_ready && gr != GBW'(NG)) begin
                    if (wi == '0) sc <= rd_data;
                    if (endw) begin
                        wi <= '0;
                        gr <= gr + GBW'(1);
                    end else begin
                        wi <= wi + 16'd1;
                    end
                end
            end
        end
    end
    always_ff @(posedge clk) if (start && busy) $error("lm_pstream: start while busy");
endmodule
