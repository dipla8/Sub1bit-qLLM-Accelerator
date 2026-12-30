// O5 accel_sim: SIMULATION top: accel_core on NCH simulated memory channels (ddr_model, 3 read ports + 1 write port
// each). ld loads $IMGDIR/ddr<c>.hex into channel c (golden/images.py). Statistics: per channel DDR words per read
// port (st_rd: weights, KV, aux), written words, idle cycles; busy cycles of the core.
module accel_sim #(
    parameter int NL        = 2,
    parameter int NV        = 1024,
    parameter int K         = 64,
    parameter int PMAX      = 64,
    parameter int AW        = 18,
    parameter int WPL       = 24224,
    parameter int KVBASE    = 49152,
    parameter int AUXBASE   = 65536,
    parameter int BWN       = 1000,
    parameter int BWD       = 1000,
    parameter int LAT       = 40,
    parameter int OCN       = 7,
    parameter int NCH       = 4
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              ld,
    input  logic              ws_run,
    input  logic              ws_load,
    input  logic              start,
    input  logic [15:0]       plen,
    input  logic [15:0]       max_new,
    input  logic [17:0]       eos,
    output logic              busy,
    input  logic              p_valid,
    output logic              p_ready,
    input  logic [17:0]       p_id,
    output logic              o_valid,
    input  logic              o_ready,
    output logic [17:0]       o_id,
    output logic              o_last,
    input  logic              pw_valid,
    input  logic [17:0]       pw_addr,
    input  logic [511:0]      pw_data,
    output logic [NCH*96-1:0] st_rd,
    output logic [NCH*32-1:0] st_wr,
    output logic [NCH*32-1:0] st_idle,
    output logic [31:0]       busy_cyc
);
    logic [3*NCH-1:0]     rq_v, rq_r, rd_v, rd_r;
    logic [3*NCH*AW-1:0]  rq_a;
    logic [3*NCH*16-1:0]  rq_l;
    logic [3*NCH*512-1:0] rd_d;
    logic [NCH-1:0]       wr_v, wr_r;
    logic [NCH*AW-1:0]    wr_a;
    logic [NCH*512-1:0]   wr_d;
    logic [NCH*64-1:0]    wr_s;

    accel_core #(.NL(NL), .LW(5), .NV(NV), .K(K), .IDW(18), .PW(16), .NGW(16), .PMAX(PMAX), .AW(AW), .WPL(WPL),
                 .KVBASE(KVBASE), .AUXBASE(AUXBASE), .OCN(OCN), .NCH(NCH)) u_core (
        .clk, .rst_n, .start, .plen, .max_new, .eos, .busy, .p_valid, .p_ready, .p_id, .o_valid, .o_ready, .o_id,
        .o_last, .pw_valid, .pw_addr, .pw_data, .wr_quiet(1'b1), .ws_run, .ws_load,
        .rq_valid(rq_v), .rq_ready(rq_r), .rq_addr(rq_a), .rq_len(rq_l), .rd_valid(rd_v), .rd_ready(rd_r), .rd_data(rd_d), .wr_valid(wr_v), .wr_ready(wr_r), .wr_addr(wr_a),
        .wr_data(wr_d), .wr_strb(wr_s)
    );

    for (genvar c = 0; c < NCH; c++) begin : ch
        logic [31:0] stv;
        ddr_model #(.NR(3), .AW(AW), .LAT(LAT), .BWN(BWN), .BWD(BWD), .ID(c)) u_ddr (
            .clk, .rst_n, .ld, .rq_valid(rq_v[3*c +: 3]), .rq_ready(rq_r[3*c +: 3]), .rq_addr(rq_a[3*c*AW +: 3*AW]),
            .rq_len(rq_l[3*c*16 +: 48]), .rd_valid(rd_v[3*c +: 3]), .rd_ready(rd_r[3*c +: 3]),
            .rd_data(rd_d[3*c*512 +: 3*512]), .wr_valid(wr_v[c]), .wr_ready(wr_r[c]), .wr_addr(wr_a[c*AW +: AW]),
            .wr_data(wr_d[c*512 +: 512]), .wr_strb(wr_s[c*64 +: 64]), .st_rd(st_rd[c*96 +: 96]),
            .st_wr(st_wr[c*32 +: 32]), .st_starved(stv), .st_idle(st_idle[c*32 +: 32])
        );
        wire unused_s = &{1'b0, stv};
    end

    always_ff @(posedge clk)
        if (!rst_n) busy_cyc <= '0;
        else if (busy) busy_cyc <= busy_cyc + 32'd1;
endmodule
