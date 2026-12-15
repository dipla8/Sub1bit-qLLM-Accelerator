// M1 ddr_model: SIMULATION-ONLY model of one DDR4 channel as the accelerator sees it (512-bit words).
// Not synthesizable as a memory (it is DEPTH x 512 bits of flops/array with $readmemh); on the board this is the
// Alveo shell's DDR controller + an AXI interconnect. It exists so the decode pipeline is tested with a realistic
// memory: limited bandwidth shared by several streams, a long read latency, in-order return per stream.
//
//   rq_*[p] : read request of port p: rq_len words from word address rq_addr (a burst; any length >= 1)
//   rd_*[p] : the data of port p's requests, in order. Each port has its own return FIFO of RFD words, so a slow
//             consumer on one port never blocks the others (separate AXI IDs / channels on the board)
//   wr_*    : write port, one word with a byte strobe (64 bits); applied immediately and costs one word of bandwidth
// Bandwidth: one shared bucket gains BWN/BWD words per cycle (capped at 2 words); each served word (read or write)
// costs 1. The U250's DDR4-2400 x72 channel moves ~14.5 GB/s at 300 MHz = 0.755 words/cycle (BWN/BWD = 755/1000).
// A word is served for the next port with an open request and room in its return FIFO (round robin over ports),
// and becomes visible on rd_* LAT cycles later (DRAM + controller latency, ~130 ns at 300 MHz).
// Statistics for M3 (outputs): words served per read port (st_rd), words written (st_wr), cycles with bandwidth
// unused while some port had an open request (st_starved: its return FIFO was full), cycles with no request at all
// (st_idle).
// Memory image: ld (one cycle) loads $IMGDIR/ddr<ID>.hex ($readmemh format, @address lines allowed; IMGDIR from
// the plusarg +IMGDIR=<dir>), so a test can write the file at run time and then load it.
module ddr_model #(
    parameter int    NR    = 2,
    parameter int    AW    = 20,                 // word address width: 2^AW words (64 MiB of sim memory at 20)
    parameter int    LAT   = 40,
    parameter int    BWN   = 755,
    parameter int    BWD   = 1000,
    parameter int    RQD   = 4,
    parameter int    RFD   = 64,
    parameter int    ID    = 0
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 ld,
    input  logic [NR-1:0]        rq_valid,
    output logic [NR-1:0]        rq_ready,
    input  logic [NR*AW-1:0]     rq_addr,
    input  logic [NR*16-1:0]     rq_len,
    output logic [NR-1:0]        rd_valid,
    input  logic [NR-1:0]        rd_ready,
    output logic [NR*512-1:0]    rd_data,
    input  logic                 wr_valid,
    output logic                 wr_ready,
    input  logic [AW-1:0]        wr_addr,
    input  logic [511:0]         wr_data,
    input  logic [63:0]          wr_strb,
    output logic [NR*32-1:0]     st_rd,
    output logic [31:0]          st_wr,
    output logic [31:0]          st_starved,
    output logic [31:0]          st_idle
);
    localparam int RW  = $clog2(RFD + 1);
    localparam int PW  = (NR > 1) ? $clog2(NR) : 1;
    localparam int BKW = $clog2(3 * BWD + 1);

    logic [511:0] mem [1 << AW];
    string        imgdir;
    always @(posedge clk)
        if (ld) begin
            if (!$value$plusargs("IMGDIR=%s", imgdir)) $error("ddr_model: no +IMGDIR plusarg");
            $readmemh($sformatf("%s/ddr%0d.hex", imgdir, ID), mem);
        end

    // ---------------------------------------------------------------- time and bandwidth bucket
    logic [31:0]    now;
    logic [BKW-1:0] bucket;
    logic           tok;                       // a word may be served this cycle
    assign tok = bucket >= BKW'(BWD);

    // ---------------------------------------------------------------- per port: request queue, cursor, return FIFO
    logic [NR-1:0]      cur_v, want, serve, rq_pop, q_v;
    logic [AW-1:0]      cur_a [NR];
    logic [15:0]        cur_n [NR];
    logic [AW+15:0]     q_d   [NR];
    logic [NR-1:0]      f_rdy, f_v;
    logic [512+31:0]    f_d   [NR];
    logic [RW-1:0]      f_cnt [NR];

    for (genvar p = 0; p < NR; p++) begin : port
        logic [$clog2(RQD+1)-1:0] q_cnt;
        sync_fifo #(.W(AW + 16), .DEPTH(RQD)) u_rq (
            .clk, .rst_n, .s_valid(rq_valid[p]), .s_ready(rq_ready[p]),
            .s_data({rq_addr[p*AW +: AW], rq_len[p*16 +: 16]}),
            .m_valid(q_v[p]), .m_ready(rq_pop[p]), .m_data(q_d[p]), .count(q_cnt)
        );
        assign rq_pop[p] = q_v[p] && !cur_v[p];
        assign want[p]   = cur_v[p] && f_cnt[p] < RW'(RFD);

        sync_fifo #(.W(512 + 32), .DEPTH(RFD)) u_rf (
            .clk, .rst_n, .s_valid(serve[p]), .s_ready(f_rdy[p]),
            .s_data({mem[cur_a[p]], now + 32'(LAT)}),
            .m_valid(f_v[p]), .m_ready(rd_valid[p] && rd_ready[p]), .m_data(f_d[p]), .count(f_cnt[p])
        );
        assign rd_valid[p]            = f_v[p] && now >= f_d[p][31:0];
        assign rd_data[p*512 +: 512]  = f_d[p][512+31:32];

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                cur_v[p] <= 1'b0;
            end else if (rq_pop[p]) begin
                cur_v[p] <= q_d[p][15:0] != 16'd0;
                cur_a[p] <= q_d[p][AW+15:16];
                cur_n[p] <= q_d[p][15:0];
            end else if (serve[p]) begin
                cur_a[p] <= cur_a[p] + AW'(1);
                cur_n[p] <= cur_n[p] - 16'd1;
                if (cur_n[p] == 16'd1) cur_v[p] <= 1'b0;
            end
        end
        wire unused_q = &{1'b0, q_cnt};
    end

    // ---------------------------------------------------------------- arbiter: writes first, then round robin
    logic [PW-1:0]  rr;
    logic           wserve;
    logic [BKW-1:0] bk_next;
    assign bk_next = ((serve != '0 || wserve) ? bucket - BKW'(BWD) : bucket) + BKW'(BWN);
    assign wserve   = wr_valid && tok;
    assign wr_ready = tok;
    always_comb begin
        serve = '0;
        if (tok && !wr_valid)
            for (int k = 0; k < NR; k++)
                if (serve == '0 && want[PW'((32'(rr) + k) % NR)]) serve[PW'((32'(rr) + k) % NR)] = 1'b1;
    end

    // ---------------------------------------------------------------- statistics (M3)
    logic [31:0] st_words [NR];
    for (genvar p = 0; p < NR; p++) begin : stat
        assign st_rd[p*32 +: 32] = st_words[p];
    end

    always_ff @(posedge clk) begin
        if (wserve)
            for (int b = 0; b < 64; b++)
                if (wr_strb[b]) mem[wr_addr][b*8 +: 8] <= wr_data[b*8 +: 8];
        if (!rst_n) begin
            now        <= '0;
            bucket     <= '0;
            rr         <= '0;
            st_wr      <= '0;
            st_starved <= '0;
            st_idle    <= '0;
            for (int p = 0; p < NR; p++) st_words[p] <= '0;
        end else begin
            now    <= now + 32'd1;
            bucket <= (bk_next > BKW'(2 * BWD)) ? BKW'(2 * BWD) : bk_next;
            for (int p = 0; p < NR; p++)
                if (serve[p]) begin
                    st_words[p] <= st_words[p] + 32'd1;
                    rr          <= PW'((p + 1) % NR);
                end
            if (wserve) st_wr <= st_wr + 32'd1;
            if (tok && serve == '0 && !wserve && cur_v != '0) st_starved <= st_starved + 32'd1;
            if (cur_v == '0 && q_v == '0 && !wr_valid) st_idle <= st_idle + 32'd1;
        end
    end

    always_ff @(posedge clk)
        for (int p = 0; p < NR; p++)
            if (serve[p] && !f_rdy[p]) $error("ddr_model: return FIFO overflow");
endmodule
