// uram_sdp: a deep on-chip RAM in UltraRAM: one write port, one read port. A read's data is on rd, with rvalid, LAT
// cycles after re. The LAT - 1 registers behind the array let Vivado pipeline the URAM cascade (UG901's UltraRAM
// template: every stage has its own enable). Contents survive a reset. Reading an address in the cycle it is written
// is not allowed (weight_streamer reads only after it has written everything).
module uram_sdp #(
    parameter int W     = 512,
    parameter int DEPTH = 4096,
    parameter int LAT   = 8
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] wa,
    input  logic [W-1:0]             wd,
    input  logic                     re,
    input  logic [$clog2(DEPTH)-1:0] ra,
    output logic                     rvalid,
    output logic [W-1:0]             rd
);
    initial assert (LAT >= 2) else $error("uram_sdp: LAT >= 2");

    (* ram_style = "ultra" *) logic [W-1:0] mem [DEPTH];
    logic [W-1:0] pipe [LAT];
    logic [LAT-1:0] v;

    always_ff @(posedge clk) if (we) mem[wa] <= wd;
    always_ff @(posedge clk) if (re) pipe[0] <= mem[ra];
    always_ff @(posedge clk)
        for (int i = 1; i < LAT; i++) if (v[i-1]) pipe[i] <= pipe[i-1];
    always_ff @(posedge clk)
        if (!rst_n) v <= '0;
        else        v <= {v[LAT-2:0], re};

    assign rvalid = v[LAT-1];
    assign rd     = pipe[LAT-1];
endmodule
