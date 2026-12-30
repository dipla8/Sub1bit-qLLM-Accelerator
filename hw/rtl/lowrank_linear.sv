// U4 lowrank_linear: the whole NanoQuant linear y = s_post . (U . (V . (s_pre . x))) for one slice holding all
// ranks, stages a-e fused (x_feed + lowrank_slice + slice_reduce with one slice + out_conv). Bit-exact with
// lowrank_golden.linear()["out"]. With several slices, each runs lowrank_slice on its rank range (decoder_layer).
//   x_* : x and s_pre, PL bf16 each per beat      w_* : weight words (golden/packer.py)
//   so_*: s_post, OL bf16 per beat                m_* : the bf16 outputs, OL per beat (OUT/OL beats per linear)
module lowrank_linear #(
    parameter int IN    = 2048,
    parameter int OUT   = 1024,
    parameter int RS    = 640,
    parameter int LANES = 512,
    parameter int XW    = 16,
    parameter int GROUP = 0,
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int ZW    = 30,
    parameter int YW    = 40,
    parameter int PL    = 32,
    parameter int OL    = 32,
    parameter int EW    = 12
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                x_valid,
    output logic                x_ready,
    input  logic [PL*16-1:0]    x_x,
    input  logic [PL*16-1:0]    x_sp,
    input  logic                w_valid,
    output logic                w_ready,
    input  logic [LANES-1:0]    w_data,
    input  logic                so_valid,
    output logic                so_ready,
    input  logic [OL*16-1:0]    so_data,
    output logic                m_valid,
    input  logic                m_ready,
    output logic [OL*16-1:0]    m_out
);
    localparam int NG = 16;
    logic                       p_valid, p_ready, y_valid, y_ready;
    logic [NG*YW-1:0]           p;
    logic [2*NG*42-1:0]         y;
    logic signed [EW-1:0]       pez, ez;

    // one fixed shape: the runtime shape inputs of the slice are tied to the parameters
    localparam int XWW = (IN / LANES > 1) ? $clog2(IN / LANES) : 1;
    localparam int OWW = (OUT / LANES > 1) ? $clog2(OUT / LANES) : 1;
    localparam int RSW = $clog2(RS);
    logic                       q_valid, q_ready, q_last;
    logic [PL*XW-1:0]           q_q;
    logic [SHW-1:0]             q_sh;
    logic signed [EW-1:0]       q_ez;
    logic [XWW+OWW+RSW-1:0]     q_cfg;
    x_feed #(.NS(1), .IN(IN), .LANES(LANES), .PL(PL), .XW(XW), .GROUP(GROUP), .DZ(DZ), .SHW(SHW), .EW(EW), .XWW(XWW),
             .CW(OWW + RSW)) u_x (
        .clk, .rst_n, .x_valid, .x_ready, .x_x, .x_sp, .x_wxl(XWW'(IN / LANES - 1)),
        .x_cfg({OWW'(OUT / LANES - 1), RSW'(RS - 1)}), .q_valid, .q_ready, .q_q, .q_sh, .q_last, .q_ez, .q_cfg
    );
    lowrank_slice #(.IN(IN), .OUT(OUT), .RS(RS), .LANES(LANES), .XW(XW), .DZ(DZ), .SHW(SHW), .ZW(ZW), .YW(YW), .PL(PL),
                    .EW(EW)) u_s (
        .clk, .rst_n, .q_valid, .q_ready, .q_q, .q_sh, .q_last, .q_ez, .q_cfg, .w_valid, .w_ready, .w_data,
        .m_valid(p_valid), .m_ready(p_ready), .m_y(p), .m_ez(pez)
    );
    slice_reduce #(.NS(1), .IL(NG), .YW(YW), .OW(42), .EW(EW)) u_r (
        .clk, .rst_n, .s_valid(p_valid), .s_ready(p_ready), .s_y(p), .s_ez(pez),
        .m_valid(y_valid), .m_ready(y_ready), .m_y(y), .m_ez(ez)
    );
    out_conv #(.LANES(2 * NG), .YW(42), .OL(OL), .EW(EW)) u_e (
        .clk, .rst_n, .s_valid(y_valid), .s_ready(y_ready), .s_y(y), .s_ez(ez),
        .so_valid, .so_ready, .so_data, .m_valid, .m_ready, .m_out
    );
endmodule
