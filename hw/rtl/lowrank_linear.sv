// U4 lowrank_linear: the whole NanoQuant linear y = s_post . (U . (V . (s_pre . x))) for one slice holding all
// ranks, stages a-e fused (lowrank_slice + out_conv). Bit-exact with lowrank_golden.linear()["out"].
// With several slices, each runs lowrank_slice on its rank range and stage e follows the cross-slice sum (L6).
//   x_* : x and s_pre, PL bf16 each per beat      w_* : weight record stream (512-bit words)
//   so_*: s_post, OL bf16 per beat                m_* : the bf16 outputs, OL per beat (OUT/OL beats per linear)
module lowrank_linear #(
    parameter int IN    = 2048,
    parameter int OUT   = 1024,
    parameter int RS    = 640,
    parameter int D     = 6,
    parameter int LANES = 512,
    parameter int XW    = 16,
    parameter int GROUP = 0,
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int ZW    = 30,
    parameter int ACCW  = 40,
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
    logic                       y_valid, y_ready;
    logic [LANES*ACCW-1:0]      y;
    logic signed [EW-1:0]       ez;

    // one fixed shape: the runtime shape inputs of the slice are tied to the parameters
    localparam int XWW = (IN / LANES > 1) ? $clog2(IN / LANES) : 1;
    localparam int OWW = (OUT / LANES > 1) ? $clog2(OUT / LANES) : 1;
    localparam int TW  = $clog2(RS + D + 1);
    localparam logic [XWW-1:0] XWL = XWW'(IN / LANES - 1);
    localparam logic [OWW-1:0] XOL = OWW'(OUT / LANES - 1);
    localparam logic [TW-1:0]  XRL = TW'(RS - 1);
    lowrank_slice #(.IN(IN), .OUT(OUT), .RS(RS), .D(D), .LANES(LANES), .XW(XW), .GROUP(GROUP), .DZ(DZ),
                    .SHW(SHW), .ZW(ZW), .ACCW(ACCW), .PL(PL), .EW(EW)) u_s (
        .clk, .rst_n, .x_valid, .x_ready, .x_x, .x_sp, .x_wxl(XWL), .x_wol(XOL), .x_rsl(XRL), .w_valid, .w_ready, .w_data,
        .m_valid(y_valid), .m_ready(y_ready), .m_y(y), .m_ez(ez)
    );

    out_conv #(.LANES(LANES), .YW(ACCW), .OL(OL), .EW(EW)) u_e (
        .clk, .rst_n, .s_valid(y_valid), .s_ready(y_ready), .s_y(y), .s_ez(ez),
        .so_valid, .so_ready, .so_data, .m_valid, .m_ready, .m_out
    );
endmodule
