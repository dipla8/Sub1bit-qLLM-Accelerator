// M2 weight_streamer: FINAL PLAN step 3 "stream the weights": one per DDR channel. Reads the channel's weight blob
// (NWORDS words at BASE: every layer's records for this slice, in execution order q k v o gate up down, layer 0 ..
// NL-1) in bursts of up to BURST words, forever: after the last word it starts again at BASE, because the next
// token runs the same layers in the same order. The records never depend on the data, so the stream needs no
// control from the engine at all: the slice simply stops taking words when it waits for its next x vector, the
// FIFO fills, and the streamer stops issuing.
//   rq_* / rd_* : the DDR read port (ddr_model or the shell's AXI master), in-order return
//   m_*         : the records, one 512-bit word per cycle into lowrank_slice w_*
// A burst is issued only when the FIFO has room for it counting the words still in flight, so rd_ready is always 1
// (the DDR side never stalls on us) and no word is dropped. FD >= 2 * BURST keeps the channel busy across the
// return latency (asserted by tb/weight_streamer: with BURST = 64, FD = 256 the stream runs at the DDR rate).
module weight_streamer #(
    parameter int AW     = 22,
    parameter int BASE   = 0,
    parameter int NWORDS = 1024,
    parameter int BURST  = 64,
    parameter int FD     = 256
) (
    input  logic            clk,
    input  logic            rst_n,
    output logic            rq_valid,
    input  logic            rq_ready,
    output logic [AW-1:0]   rq_addr,
    output logic [15:0]     rq_len,
    input  logic            rd_valid,
    output logic            rd_ready,
    input  logic [511:0]    rd_data,
    output logic            m_valid,
    input  logic            m_ready,
    output logic [511:0]    m_data
);
    localparam int CW = $clog2(FD + 1);
    localparam int NW = $clog2(NWORDS + 1);

    initial assert (FD >= BURST && NWORDS >= 1) else $error("weight_streamer: FD must hold a burst");

    logic [NW-1:0] off;                 // offset of the next request in the blob
    logic [CW-1:0] fcnt, inflight;
    logic [15:0]   blen;
    logic          fifo_rdy;

    assign blen     = (32'(NWORDS) - 32'(off) < BURST) ? 16'(32'(NWORDS) - 32'(off)) : 16'(BURST);
    assign rq_valid = rst_n && (32'(fcnt) + 32'(inflight) + 32'(blen) <= FD);
    assign rq_addr  = AW'(BASE + 32'(off));
    assign rq_len   = blen;
    assign rd_ready = 1'b1;

    sync_fifo #(.W(512), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(rd_valid), .s_ready(fifo_rdy), .s_data(rd_data),
        .m_valid, .m_ready, .m_data, .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            off      <= '0;
            inflight <= '0;
        end else begin
            if (rq_valid && rq_ready) off <= (32'(off) + 32'(blen) == NWORDS) ? '0 : off + NW'(blen);
            inflight <= inflight + ((rq_valid && rq_ready) ? CW'(blen) : '0) - CW'(rd_valid);
        end
    end

    always_ff @(posedge clk) if (rd_valid && !fifo_rdy) $error("weight_streamer: FIFO overflow");
endmodule
