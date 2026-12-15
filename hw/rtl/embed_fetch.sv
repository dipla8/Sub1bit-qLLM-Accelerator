// O3 embed_fetch: the embedding row of a token id, from DDR into a row FIFO that the layer stack reads as x.
//
//   f_* : token ids to fetch (in order). Each accepted id becomes one read request rq_* for NW words at word address
//         BASE + id * NW (the bf16 row: H = 2048 -> NW = 64 words). A request is only issued when the FIFO has room
//         for the whole row, counting words still in flight, so rd_* never stalls (rd_ready is always 1).
//   rd_*: the read data, in request order (an AXI read channel with in-order return).
//   x_* : the rows, NW words each, x_last on each row's final word.
// The FIFO holds ROWS rows (2 by default): during the prompt the next token's row is fetched while the layers still
// run on the current one, so the DDR latency of the fetch is hidden. In decode the id is only known after the
// lm_head, so the fetch latency is on the critical path once per token (about 0.1 us, against ~ms per token).
//
// Latency: rq_* follows f_* combinationally (the request is the handshake); a word read is on x_* 1 cycle after rd_*.
module embed_fetch #(
    parameter int NW   = 64,
    parameter int IDW  = 18,
    parameter int AW   = 32,
    parameter int BASE = 0,
    parameter int ROWS = 2
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            f_valid,
    output logic            f_ready,
    input  logic [IDW-1:0]  f_id,
    output logic            rq_valid,
    input  logic            rq_ready,
    output logic [AW-1:0]   rq_addr,
    output logic [15:0]     rq_len,
    input  logic            rd_valid,
    output logic            rd_ready,
    input  logic [511:0]    rd_data,
    output logic            x_valid,
    input  logic            x_ready,
    output logic [511:0]    x_data,
    output logic            x_last
);
    localparam int DEPTH = 1 << $clog2(NW * ROWS);
    localparam int CW    = $clog2(DEPTH + 1);
    localparam int WW    = (NW > 1) ? $clog2(NW) : 1;

    logic [CW-1:0] cnt, pend;
    logic          room, fifo_rdy;
    assign room     = (32'(cnt) + 32'(pend) + NW) <= DEPTH;
    assign rq_valid = f_valid && room;
    assign f_ready  = rq_ready && room;
    assign rq_addr  = AW'(BASE) + AW'(f_id) * AW'(NW);
    assign rq_len   = 16'(NW);
    assign rd_ready = 1'b1;

    sync_fifo #(.W(512), .DEPTH(DEPTH)) u_row (
        .clk, .rst_n, .s_valid(rd_valid), .s_ready(fifo_rdy), .s_data(rd_data),
        .m_valid(x_valid), .m_ready(x_ready), .m_data(x_data), .count(cnt)
    );

    logic [WW-1:0] xw;
    assign x_last = xw == WW'(NW - 1);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pend <= '0;
            xw   <= '0;
        end else begin
            pend <= pend + ((f_valid && f_ready) ? CW'(NW) : '0) - CW'(rd_valid);
            if (x_valid && x_ready) xw <= x_last ? '0 : xw + WW'(1);
            if (rd_valid && !fifo_rdy) $error("embed_fetch: row FIFO overflow");
        end
    end
endmodule
