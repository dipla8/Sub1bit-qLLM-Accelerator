// Whole-model simulation top for tb/paris: accel_core (the complete accelerator, board parameters) on NCH memory channel
// models whose contents come from sim.cpp (memory-mapped files, so the full 1.7B model fits in a laptop's memory).
// Besides the clocked design it reports to sim.cpp, through DPI, what the test prints and checks:
//   layer_word  the 64 words of the hidden state after every layer (compared bit for bit with the software model)
//   cand        every exactly rescored lm_head candidate (NCH channels x K), lm_ez the exponent of the hidden state
// pick is high in the cycle in which the lm_head hands its choice to the token loop, before it is taken.
module paris_tb #(
    parameter int NL = 28, NV = 151936, PMAX = 2048, AW = 26, WPL = 24224, KVBASE = 1 << 20, AUXBASE = 1 << 21, OCN = 7,
                  NCH = 4, BWN = 755
) (
    input  logic         clk, rst_n, ws_run, start,
    input  logic [15:0]  plen, max_new,
    input  logic [17:0]  eos,
    output logic         busy,
    input  logic         p_valid,
    output logic         p_ready,
    input  logic [17:0]  p_id,
    input  logic         pw_valid,
    input  logic [17:0]  pw_addr,
    input  logic [511:0] pw_data,
    output logic         o_valid, o_last,
    output logic [17:0]  o_id,
    output logic         pick,
    output logic [17:0]  pick_id,
    output logic [31:0]  st_rd [3*NCH],
    output logic [31:0]  st_wr [NCH]
);
    import "DPI-C" context function void layer_word(input int pos, input int lay, input int i, input bit [511:0] d);
    import "DPI-C" context function void cand(input int c, input int idx, input longint pm, input int e);
    import "DPI-C" context function void lm_ez(input int ez);

    logic [3*NCH-1:0]     rq_v, rq_r, rd_v, rd_r;
    logic [3*NCH*AW-1:0]  rq_a;
    logic [3*NCH*16-1:0]  rq_l;
    logic [3*NCH*512-1:0] rd_d;
    logic [NCH-1:0]       wr_v, wr_r;
    logic [NCH*AW-1:0]    wr_a;
    logic [NCH*512-1:0]   wr_d;
    logic [NCH*64-1:0]    wr_s;

    accel_core #(.NL(NL), .LW(5), .NV(NV), .K(64), .IDW(18), .PW(16), .NGW(16), .PMAX(PMAX), .AW(AW), .WPL(WPL),
                 .KVBASE(KVBASE), .AUXBASE(AUXBASE), .OCN(OCN), .NCH(NCH)) u_core (
        .clk, .rst_n, .start, .plen, .max_new, .eos, .busy, .p_valid, .p_ready, .p_id, .o_valid, .o_ready(1'b1),
        .o_id, .o_last, .pw_valid, .pw_addr, .pw_data, .wr_quiet(1'b1), .ws_run, .ws_load(1'b1),
        .rq_valid(rq_v), .rq_ready(rq_r), .rq_addr(rq_a), .rq_len(rq_l), .rd_valid(rd_v), .rd_ready(rd_r),
        .rd_data(rd_d), .wr_valid(wr_v), .wr_ready(wr_r), .wr_addr(wr_a), .wr_data(wr_d), .wr_strb(wr_s)
    );

    for (genvar c = 0; c < NCH; c++) begin : ch
        logic [95:0] rd3;
        logic [31:0] unused_st, unused_id;
        ddr_file #(.NR(3), .AW(AW), .LAT(40), .BWN(BWN), .BWD(1000), .ID(c)) u_ddr (
            .clk, .rst_n, .rq_valid(rq_v[3*c +: 3]), .rq_ready(rq_r[3*c +: 3]), .rq_addr(rq_a[3*c*AW +: 3*AW]),
            .rq_len(rq_l[3*c*16 +: 48]), .rd_valid(rd_v[3*c +: 3]), .rd_ready(rd_r[3*c +: 3]),
            .rd_data(rd_d[3*c*512 +: 3*512]), .wr_valid(wr_v[c]), .wr_ready(wr_r[c]), .wr_addr(wr_a[c*AW +: AW]),
            .wr_data(wr_d[c*512 +: 512]), .wr_strb(wr_s[c*64 +: 64]), .st_rd(rd3), .st_wr(st_wr[c]),
            .st_starved(unused_st), .st_idle(unused_id)
        );
        for (genvar p = 0; p < 3; p++) begin : pt
            assign st_rd[3*c+p] = rd3[32*p +: 32];
        end
        always_ff @(posedge clk)
            if (rst_n && u_core.u_lm.ch[c].u_v4.e3v && u_core.u_lm.ch[c].u_v4.mx_ready)
                cand(c, 32'(u_core.u_lm.ch[c].u_v4.e3i), 64'(u_core.u_lm.ch[c].u_v4.e3pm),
                     32'(u_core.u_lm.ch[c].u_v4.e3e));
    end

    assign pick    = u_core.hr_valid && u_core.hr_ready;
    assign pick_id = u_core.hr_id;
    always_ff @(posedge clk) if (rst_n) begin
        if (u_core.e_done && u_core.gst == 3'd4)          // G_LRUN: a layer (not the final norm) has finished
            for (int i = 0; i < 64; i++) layer_word(32'(u_core.l_pos), 32'(u_core.l_idx), i, u_core.u_layer.hbuf[i]);
        if (u_core.u_lm.qv && u_core.u_lm.ql && &u_core.u_lm.q_rdy) lm_ez(32'($signed(u_core.u_lm.unused_ez)));
    end
endmodule
