// M2 weight_streamer: FINAL PLAN step 3 "stream the weights": one per DDR channel. Streams the channel's weight
// records (NWORDS words: every layer's records for this slice, in execution order q k v o gate up down, layer 0 ..
// NL-1) forever: after the last word it starts again, because the next token runs the same layers in the same order.
// The records never depend on the data, so the stream needs no control from the engine at all: the slice simply
// stops taking words when it waits for its next x vector, the FIFO fills, and the streamer stops issuing.
//   rq_* / rd_* : the DDR read port (ddr_model or the shell's AXI master), in-order return, bursts of up to BURST
//   m_*         : the records, one 512-bit word per cycle into lowrank_slice w_*
// A burst is issued only when the FIFO has room for it counting the words still in flight, so rd_ready is always 1
// (the DDR side never stalls on us) and no word is dropped. FD >= 2 * BURST keeps the channel busy across the
// return latency (asserted by tb/ddr_model: with BURST = 64, FD = 256 the stream runs at the DDR rate).
//
// OCN > 0: every OCN-th word of the stream comes from on-chip UltraRAM instead of DDR, so the slice sees
// OCN / (OCN - 1) times the DDR rate (0.755 -> 0.881 words per cycle for OCN = 7). Word p of the loop is on chip
// when p % OCN == OCN - 1: NOC = NWORDS / OCN words. The blob in DDR has the same NWORDS words at BASE, reordered
// (golden/images.py split_blob): first the NWORDS - NOC streamed words, then the NOC on-chip words.
//   oc_load     : sampled while rst_n is low. 1: first copy the on-chip words from DDR into the UltraRAM (once, NOC
//                 words at the DDR rate: 0.4 ms for 28 layers), then stream. 0: they are still there from an earlier
//                 run (a reset does not clear them).
module weight_streamer #(
    parameter int AW     = 22,
    parameter int BASE   = 0,
    parameter int NWORDS = 1024,
    parameter int BURST  = 64,
    parameter int FD     = 256,
    parameter int OCN    = 0
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            oc_load,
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
    localparam int CW  = $clog2(FD + 1);
    localparam int NW  = $clog2(NWORDS + 1);
    localparam int NOC = (OCN > 0) ? NWORDS / OCN : 0;      // words on chip
    localparam int NDD = NWORDS - NOC;                      // words streamed from DDR

    initial assert (FD >= BURST && NWORDS >= 1 && OCN != 1) else $error("weight_streamer: FD must hold a burst, OCN 0 or >= 2");

    logic [NW-1:0] off, lim;            // offset of the next request in the blob; end of the region being read
    logic [CW-1:0] fcnt, inflight;
    logic [15:0]   blen;
    logic          fifo_rdy, fire, bok, ldrq, s_fifo, d_valid, d_ready;
    logic [511:0]  d_data;

    // After each request: 1 the next burst's length, 2 whether the FIFO has room for it (it can only gain room until
    // the request) and the offset after it. Two idle cycles per burst of 64 words.
    // The load (ldrq) reads [NDD, NWORDS) once; the stream then loops over [0, NDD).
    logic [NW-1:0] offn;
    logic          wrap;
    assign fire = rq_valid && rq_ready;
    assign lim  = ldrq ? NW'(NWORDS) : NW'(NDD);
    always_ff @(posedge clk) begin
        blen     <= (32'(lim) - 32'(off) < BURST) ? 16'(32'(lim) - 32'(off)) : 16'(BURST);
        bok      <= rst_n && !fire;
        rq_valid <= rst_n && !fire && bok && (32'(fcnt) + 32'(inflight) + 32'(blen) <= FD);
        wrap     <= 32'(off) + 32'(blen) == 32'(lim);
        offn     <= (32'(off) + 32'(blen) == 32'(lim)) ? '0 : off + NW'(blen);
    end
    assign rq_addr  = AW'(BASE + 32'(off));
    assign rq_len   = blen;
    assign rd_ready = 1'b1;

    sync_fifo #(.W(512), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(s_fifo), .s_ready(fifo_rdy), .s_data(rd_data),
        .m_valid(d_valid), .m_ready(d_ready), .m_data(d_data), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            off      <= (NOC > 0 && oc_load) ? NW'(NDD) : '0;
            ldrq     <= NOC > 0 && oc_load;
            inflight <= '0;
        end else begin
            if (fire) begin
                off <= offn;
                if (wrap) ldrq <= 1'b0;
            end
            inflight <= inflight + (fire ? CW'(blen) : '0) - CW'(rd_valid);
        end
    end

    if (NOC == 0) begin : no_oc
        assign s_fifo  = rd_valid;
        assign m_valid = d_valid;
        assign m_data  = d_data;
        assign d_ready = m_ready;
    end else begin : oc
        localparam int OAW  = $clog2(NOC);
        localparam int OLAT = 12;                           // UltraRAM read latency
        localparam int OFD  = 16;                           // on-chip words read ahead
        initial assert ((OFD - 1) * OCN > OLAT + 4) else $error("weight_streamer: OFD too small for OCN");

        // ---------------- load: the first NOC words that return go into the UltraRAM
        logic [NW-1:0]  lleft;
        logic           we;
        logic [OAW-1:0] wa, ra;
        logic [511:0]   wd;
        assign s_fifo = rd_valid && lleft == '0;
        always_ff @(posedge clk) begin
            wd <= rd_data;
            if (!rst_n) begin
                lleft <= oc_load ? NW'(NOC) : '0;
                we    <= 1'b0;
                wa    <= '1;
            end else begin
                we <= rd_valid && lleft != '0;
                if (rd_valid && lleft != '0) begin
                    lleft <= lleft - NW'(1);
                    wa    <= (32'(lleft) == NOC) ? '0 : wa + OAW'(1);
                end
            end
        end

        // ---------------- read: 0 .. NOC-1 in a loop, ahead of the stream into a small FIFO
        logic                       re, rv, o_valid, o_ready, o_rdy;
        logic [511:0]               rd, o_data;
        logic [$clog2(OFD+1)-1:0]   ocnt, oinfl;
        assign re = rst_n && lleft == '0 && !we && (32'(ocnt) + 32'(oinfl) < OFD);
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                ra    <= '0;
                oinfl <= '0;
            end else begin
                if (re) ra <= (32'(ra) == NOC - 1) ? '0 : ra + OAW'(1);
                oinfl <= oinfl + $bits(oinfl)'(re) - $bits(oinfl)'(rv);
            end
        end
        uram_sdp #(.W(512), .DEPTH(NOC), .LAT(OLAT)) u_ram (.clk, .rst_n, .we, .wa, .wd, .re, .ra, .rvalid(rv), .rd);
        sync_fifo #(.W(512), .DEPTH(OFD)) u_ofifo (
            .clk, .rst_n, .s_valid(rv), .s_ready(o_rdy), .s_data(rd),
            .m_valid(o_valid), .m_ready(o_ready), .m_data(o_data), .count(ocnt)
        );

        // ---------------- merge: words OCN-1, 2 OCN-1, ... of the loop come from the UltraRAM (registered output)
        logic [NW-1:0]            pos;
        logic [$clog2(OCN)-1:0]   ph;
        logic                     sel, room, take;
        assign room    = !m_valid || m_ready;
        assign take    = room && (sel ? o_valid : d_valid);
        assign d_ready = room && !sel;
        assign o_ready = room && sel;
        always_ff @(posedge clk) begin
            if (room) m_data <= sel ? o_data : d_data;
            if (!rst_n) begin
                m_valid <= 1'b0;
                pos     <= '0;
                ph      <= '0;
                sel     <= 1'b0;
            end else begin
                if (room) m_valid <= take;
                if (take) begin
                    if (32'(pos) == NWORDS - 1) begin
                        pos <= '0;
                        ph  <= '0;
                        sel <= 1'b0;
                    end else begin
                        pos <= pos + NW'(1);
                        ph  <= sel ? '0 : ph + $bits(ph)'(1);
                        sel <= 32'(ph) == OCN - 2;
                    end
                end
            end
        end
        always_ff @(posedge clk) if (rv && !o_rdy) $error("weight_streamer: on-chip FIFO overflow");
    end

    always_ff @(posedge clk) if (s_fifo && !fifo_rdy) $error("weight_streamer: FIFO overflow");
    wire unused_ok = &{1'b0, oc_load};
endmodule
