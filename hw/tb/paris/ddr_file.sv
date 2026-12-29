// rtl/ddr_model.sv (one DDR4 channel: same ports, latency, bandwidth and arbitration) with its contents in sim.cpp
// instead of an array, so a channel can hold the full model. Keep the timing the same as ddr_model's.
module ddr_file #(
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

    import "DPI-C" context function void memrd(input int ch, input int a, input int ver, output bit [511:0] d);
    import "DPI-C" context function void memwr(input int ch, input int a, input bit [511:0] d, input bit [63:0] strb);
    int ver;                                   // changes with every write, so the reads below are evaluated again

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
        logic [511:0] rdw;
        always_comb memrd(ID, 32'(cur_a[p]), ver, rdw);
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
            .s_data({rdw, now + 32'(LAT)}),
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
        if (wserve) begin
            memwr(ID, 32'(wr_addr), wr_data, wr_strb);
            ver <= ver + 1;
        end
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
