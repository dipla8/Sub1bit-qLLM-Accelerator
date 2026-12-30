// Test wrapper for L7 decoder_layer: the engine on NS simulated DDR channels. Channel c: ddr_model (read port 0 =
// weight_streamer c, read port 1 = kv_cache c, write port = kv_cache c; channels 4 and up only carry weights). The weight streamers stay in reset while
// ws_en = 0 (load the images first). Statistics for M3: per channel DDR words per port, written words, starved and
// idle cycles; per slice the cycles it wanted a weight word and had none (wstall); engine busy cycles. Trace (test
// trace): words each slice has taken (wtake) and each weight FIFO's fill (wfill).
module dl_tb #(
    parameter int NS     = 4,
    parameter int NL     = 2,
    parameter int PMAX   = 64,
    parameter int AW     = 17,
    parameter int KVBASE = 98304,
    parameter int BWN    = 1000,
    parameter int BWD    = 1000,
    parameter int LAT    = 40,
    parameter int WPL    = 24224,      // NS 8: 12176
    parameter int OCN    = 0
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              ld,
    input  logic              ws_en,
    input  logic              c_valid,
    output logic              c_ready,
    input  logic [1:0]        c_op,
    input  logic [4:0]        c_layer,
    input  logic [15:0]       c_pos,
    input  logic              c_load,
    output logic              done,
    output logic              busy,
    input  logic [1023:0]     cs,
    input  logic [1023:0]     sn,
    input  logic              x_valid,
    output logic              x_ready,
    input  logic [511:0]      x_data,
    output logic              f_valid,
    input  logic              f_ready,
    output logic [511:0]      f_data,
    input  logic              pw_valid,
    input  logic [17:0]       pw_addr,
    input  logic [511:0]      pw_data,
    output logic [NS*64-1:0]  st_rd,
    output logic [NS*32-1:0]  st_wr,
    output logic [NS*32-1:0]  st_starved,
    output logic [NS*32-1:0]  st_idle,
    output logic [NS*32-1:0]  wstall,
    output logic [NS*32-1:0]  wtake,      // trace: weight words each slice has taken (w_v && w_r)
    output logic [NS*16-1:0]  wfill,      // trace: words in each weight_streamer's FIFO now
    output logic [31:0]       busy_cyc
);
    logic [NS-1:0]     w_v, w_r, kq_v, kq_r, kd_v, kd_r, kw_v, kw_r;      // KV: channels 0..3 only
    logic [NS*512-1:0] w_d, kd_d, kw_d;
    logic [NS*AW-1:0]  kq_a, kw_a;
    logic [NS*16-1:0]  kq_l;
    logic [NS*64-1:0]  kw_s;
    if (NS > 4) begin : g_nokv
        assign kq_v[NS-1:4]           = '0;
        assign kd_r[NS-1:4]           = '1;
        assign kw_v[NS-1:4]           = '0;
        assign kq_a[NS*AW-1:4*AW]     = '0;
        assign kq_l[NS*16-1:4*16]     = '0;
        assign kw_a[NS*AW-1:4*AW]     = '0;
        assign kw_d[NS*512-1:4*512]   = '0;
        assign kw_s[NS*64-1:4*64]     = '0;
    end

    decoder_layer #(.NS(NS), .NL(NL), .LW(5), .PW(16), .PMAX(PMAX), .AW(AW), .KVBASE(KVBASE)) u_dl (
        .clk, .rst_n, .c_valid, .c_ready, .c_op, .c_layer, .c_pos, .c_load, .done, .busy, .cs, .sn,
        .x_valid, .x_ready, .x_data, .f_valid, .f_ready, .f_data, .pw_valid, .pw_addr, .pw_data,
        .w_valid(w_v), .w_ready(w_r), .w_data(w_d),
        .kq_valid(kq_v[3:0]), .kq_ready(kq_r[3:0]), .kq_addr(kq_a[4*AW-1:0]), .kq_len(kq_l[63:0]),
        .kd_valid(kd_v[3:0]), .kd_ready(kd_r[3:0]), .kd_data(kd_d[2047:0]), .kw_valid(kw_v[3:0]), .kw_ready(kw_r[3:0]),
        .kw_addr(kw_a[4*AW-1:0]), .kw_data(kw_d[2047:0]), .kw_strb(kw_s[255:0])
    );

    for (genvar c = 0; c < NS; c++) begin : ch
        logic          wq_v, wq_r, wd_v, wd_r;
        logic [AW-1:0] wq_a;
        logic [15:0]   wq_l;
        logic [511:0]  wd_d;
        logic [31:0]   ws_cnt, wt_cnt;
        weight_streamer #(.AW(AW), .BASE(0), .NWORDS(NL * WPL), .BURST(64), .FD(256), .OCN(OCN)) u_ws (
            .clk, .rst_n(rst_n && ws_en), .oc_load(1'b1), .rq_valid(wq_v), .rq_ready(wq_r), .rq_addr(wq_a), .rq_len(wq_l),
            .rd_valid(wd_v), .rd_ready(wd_r), .rd_data(wd_d),
            .m_valid(w_v[c]), .m_ready(w_r[c]), .m_data(w_d[c*512 +: 512])
        );
        ddr_model #(.NR(2), .AW(AW), .LAT(LAT), .BWN(BWN), .BWD(BWD), .ID(c)) u_ddr (
            .clk, .rst_n, .ld,
            .rq_valid({kq_v[c], wq_v}), .rq_ready({kq_r[c], wq_r}), .rq_addr({kq_a[c*AW +: AW], wq_a}),
            .rq_len({kq_l[c*16 +: 16], wq_l}), .rd_valid({kd_v[c], wd_v}), .rd_ready({kd_r[c], wd_r}),
            .rd_data({kd_d[c*512 +: 512], wd_d}),
            .wr_valid(kw_v[c]), .wr_ready(kw_r[c]), .wr_addr(kw_a[c*AW +: AW]), .wr_data(kw_d[c*512 +: 512]),
            .wr_strb(kw_s[c*64 +: 64]), .st_rd(st_rd[c*64 +: 64]), .st_wr(st_wr[c*32 +: 32]),
            .st_starved(st_starved[c*32 +: 32]), .st_idle(st_idle[c*32 +: 32])
        );
        always_ff @(posedge clk)
            if (!rst_n) ws_cnt <= '0;
            else if (w_r[c] && !w_v[c]) ws_cnt <= ws_cnt + 32'd1;
        assign wstall[c*32 +: 32] = ws_cnt;
        always_ff @(posedge clk)
            if (!rst_n) wt_cnt <= '0;
            else if (w_r[c] && w_v[c]) wt_cnt <= wt_cnt + 32'd1;
        assign wtake[c*32 +: 32] = wt_cnt;
        assign wfill[c*16 +: 16] = 16'(u_ws.fcnt);      // DDR words only (without the on-chip ones)
    end

    always_ff @(posedge clk)
        if (!rst_n) busy_cyc <= '0;
        else if (busy) busy_cyc <= busy_cyc + 32'd1;
endmodule
