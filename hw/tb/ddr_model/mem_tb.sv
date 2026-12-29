// Test wrapper for M1 ddr_model + M2 weight_streamer: read ports 0 and 1 are driven by the test, port 2 by a
// weight_streamer (held in reset while ws_en = 0) whose record stream comes out on m_*.
module mem_tb #(
    parameter int AW     = 17,
    parameter int LAT    = 40,
    parameter int BWN    = 755,
    parameter int BWD    = 1000,
    parameter int NWORDS = 1000,
    parameter int OCN    = 0
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            ld,
    input  logic            ws_en,
    input  logic            ws_load,
    input  logic            rq0_valid, rq1_valid,
    output logic            rq0_ready, rq1_ready,
    input  logic [AW-1:0]   rq0_addr, rq1_addr,
    input  logic [15:0]     rq0_len, rq1_len,
    output logic            rd0_valid, rd1_valid,
    input  logic            rd0_ready, rd1_ready,
    output logic [511:0]    rd0_data, rd1_data,
    input  logic            wr_valid,
    output logic            wr_ready,
    input  logic [AW-1:0]   wr_addr,
    input  logic [511:0]    wr_data,
    input  logic [63:0]     wr_strb,
    output logic            m_valid,
    input  logic            m_ready,
    output logic [511:0]    m_data,
    output logic [3*32-1:0] st_rd,
    output logic [31:0]     st_wr,
    output logic [31:0]     st_starved,
    output logic [31:0]     st_idle
);
    logic          wq_v, wq_r, wd_v, wd_r;
    logic [AW-1:0] wq_a;
    logic [15:0]   wq_l;
    logic [511:0]  wd_d;

    ddr_model #(.NR(3), .AW(AW), .LAT(LAT), .BWN(BWN), .BWD(BWD), .ID(0)) u_ddr (
        .clk, .rst_n, .ld,
        .rq_valid({wq_v, rq1_valid, rq0_valid}), .rq_ready({wq_r, rq1_ready, rq0_ready}),
        .rq_addr({wq_a, rq1_addr, rq0_addr}), .rq_len({wq_l, rq1_len, rq0_len}),
        .rd_valid({wd_v, rd1_valid, rd0_valid}), .rd_ready({wd_r, rd1_ready, rd0_ready}),
        .rd_data({wd_d, rd1_data, rd0_data}),
        .wr_valid, .wr_ready, .wr_addr, .wr_data, .wr_strb, .st_rd, .st_wr, .st_starved, .st_idle
    );

    weight_streamer #(.AW(AW), .BASE(0), .NWORDS(NWORDS), .BURST(64), .FD(256), .OCN(OCN)) u_ws (
        .clk, .rst_n(rst_n && ws_en), .oc_load(ws_load), .rq_valid(wq_v), .rq_ready(wq_r), .rq_addr(wq_a), .rq_len(wq_l),
        .rd_valid(wd_v), .rd_ready(wd_r), .rd_data(wd_d), .m_valid, .m_ready, .m_data
    );
endmodule
