// Test wrapper for L4 kv_cache: the cache unit on one ddr_model channel (one read port, the write port).
module kv_tb #(
    parameter int AW   = 14,
    parameter int HPC  = 2,
    parameter int NL   = 2,
    parameter int PMAX = 64,
    parameter int BASE = 1024
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            ld,
    input  logic            l_start,
    input  logic [4:0]      layer,
    input  logic [15:0]     pos,
    input  logic            n_valid,
    output logic            n_ready,
    input  logic [511:0]    n_data,
    input  logic [15:0]     n_scale,
    input  logic            n_head,
    input  logic            n_isv,
    input  logic            n_w,
    input  logic            a_valid,
    output logic            a_ready,
    input  logic            a_head,
    output logic            s_valid,
    input  logic            s_ready,
    output logic [511:0]    s_data,
    output logic [15:0]     s_scale,
    output logic            s_last,
    output logic            idle,
    output logic [31:0]     st_wr
);
    logic          rq_v, rq_r, rd_v, rd_r, wr_v, wr_r;
    logic [AW-1:0] rq_a, wr_a;
    logic [15:0]   rq_l;
    logic [511:0]  rd_d, wr_d;
    logic [63:0]   wr_s;
    logic [31:0]   st_rd, st_starved, st_idle;

    kv_cache #(.AW(AW), .HPC(HPC), .NL(NL), .PMAX(PMAX), .BASE(BASE), .LW(5), .PW(16)) u_kv (
        .clk, .rst_n, .l_start, .layer, .pos, .n_valid, .n_ready, .n_data, .n_scale, .n_head, .n_isv, .n_w,
        .a_valid, .a_ready, .a_head, .s_valid, .s_ready, .s_data, .s_scale, .s_last,
        .rq_valid(rq_v), .rq_ready(rq_r), .rq_addr(rq_a), .rq_len(rq_l), .rd_valid(rd_v), .rd_ready(rd_r),
        .rd_data(rd_d), .wr_valid(wr_v), .wr_ready(wr_r), .wr_addr(wr_a), .wr_data(wr_d), .wr_strb(wr_s), .idle
    );
    ddr_model #(.NR(1), .AW(AW), .ID(0)) u_ddr (
        .clk, .rst_n, .ld, .rq_valid(rq_v), .rq_ready(rq_r), .rq_addr(rq_a), .rq_len(rq_l),
        .rd_valid(rd_v), .rd_ready(rd_r), .rd_data(rd_d), .wr_valid(wr_v), .wr_ready(wr_r), .wr_addr(wr_a),
        .wr_data(wr_d), .wr_strb(wr_s), .st_rd, .st_wr, .st_starved, .st_idle
    );
    wire unused_ok = &{1'b0, st_rd, st_starved, st_idle};
endmodule
