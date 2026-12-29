// Test wrapper for the lm_head's DDR side on one channel, wired as in accel_core: lm_pstream + lm_rfetch + a table
// reader driven by the test (the embedding / RoPE port), behind rd_share on one ddr_model read port.
module lmf_tb #(
    parameter int NVC    = 288,
    parameter int P_BASE = 100,
    parameter int R_BASE = 5000,
    parameter int BWN    = 755
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          ld,
    input  logic          start,
    output logic          busy,
    output logic          p_valid,
    input  logic          p_ready,
    output logic [511:0]  p_data,
    output logic [7:0]    p_a,
    input  logic          c_valid,
    output logic          c_ready,
    input  logic [17:0]   c_idx,
    output logic          r_valid,
    input  logic          r_ready,
    output logic [511:0]  r_data,
    output logic [15:0]   r_scale,
    output logic [17:0]   r_idx,
    input  logic          t_rq_valid,
    output logic          t_rq_ready,
    input  logic [15:0]   t_rq_addr,
    input  logic [15:0]   t_rq_len,
    output logic          t_rd_valid,
    input  logic          t_rd_ready,
    output logic [511:0]  t_rd_data,
    output logic [31:0]   st_rd
);
    localparam int AW = 16;
    logic [2:0]      sq_v, sq_r, sd_v, sd_r;
    logic [3*AW-1:0] sq_a;
    logic [3*16-1:0] sq_l;
    logic            mq_v, mq_r, md_v, md_r, wr_ready;
    logic [AW-1:0]   mq_a;
    logic [15:0]     mq_l;
    logic [511:0]    sd_d, md_d;
    logic [31:0]     s1, s2, s3;

    assign sq_v[0]       = t_rq_valid;
    assign t_rq_ready    = sq_r[0];
    assign sq_a[0 +: AW] = t_rq_addr;
    assign sq_l[0 +: 16] = t_rq_len;
    assign t_rd_valid    = sd_v[0];
    assign sd_r[0]       = t_rd_ready;
    assign t_rd_data     = sd_d;

    lm_pstream #(.AW(AW), .BASE(P_BASE), .NV(NVC), .H(2048)) u_ps (
        .clk, .rst_n, .start, .busy, .rq_valid(sq_v[1]), .rq_ready(sq_r[1]), .rq_addr(sq_a[AW +: AW]),
        .rq_len(sq_l[16 +: 16]), .rd_valid(sd_v[1]), .rd_ready(sd_r[1]), .rd_data(sd_d), .p_valid, .p_ready, .p_data, .p_a
    );
    lm_rfetch #(.AW(AW), .BASE(R_BASE), .IW(18), .LGS(2)) u_rf (
        .clk, .rst_n, .c_valid, .c_ready, .c_idx, .rq_valid(sq_v[2]), .rq_ready(sq_r[2]), .rq_addr(sq_a[2*AW +: AW]),
        .rq_len(sq_l[32 +: 16]), .rd_valid(sd_v[2]), .rd_ready(sd_r[2]), .rd_data(sd_d), .r_valid, .r_ready, .r_data,
        .r_scale, .r_idx
    );
    rd_share #(.N(3), .AW(AW)) u_sh (
        .clk, .rst_n, .s_rq_valid(sq_v), .s_rq_ready(sq_r), .s_rq_addr(sq_a), .s_rq_len(sq_l), .s_rd_valid(sd_v),
        .s_rd_ready(sd_r), .s_rd_data(sd_d), .m_rq_valid(mq_v), .m_rq_ready(mq_r), .m_rq_addr(mq_a), .m_rq_len(mq_l),
        .m_rd_valid(md_v), .m_rd_ready(md_r), .m_rd_data(md_d)
    );
    ddr_model #(.NR(1), .AW(AW), .LAT(40), .BWN(BWN), .BWD(1000), .ID(0)) u_ddr (
        .clk, .rst_n, .ld, .rq_valid(mq_v), .rq_ready(mq_r), .rq_addr(mq_a), .rq_len(mq_l), .rd_valid(md_v),
        .rd_ready(md_r), .rd_data(md_d), .wr_valid(1'b0), .wr_ready, .wr_addr('0), .wr_data('0), .wr_strb('0),
        .st_rd, .st_wr(s1), .st_starved(s2), .st_idle(s3)
    );
    wire unused_ok = &{1'b0, wr_ready, s1, s2, s3};
endmodule
