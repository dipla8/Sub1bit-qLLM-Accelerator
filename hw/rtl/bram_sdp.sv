// bram_sdp: deep block RAM with one write and one pipelined read port, LAT = 3. The memory is cut into banks of BANK
// words (4096 = the depth of a 36 Kb block RAM at 9 bits), so no read path chains several RAMs:
//   1 array read   2 the RAM's own output register   3 bank mux
// One read per cycle; q holds the word of the re / ra that was there 3 cycles earlier.
module bram_sdp #(
    parameter int W     = 512,
    parameter int DEPTH = 16384,
    parameter int BANK  = 4096
) (
    input  logic                     clk,
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] wa,
    input  logic [W-1:0]             wd,
    input  logic                     re,
    input  logic [$clog2(DEPTH)-1:0] ra,
    output logic [W-1:0]             q
);
    localparam int AW = $clog2(DEPTH);
    localparam int NB = (DEPTH + BANK - 1) / BANK;
    localparam int LB = $clog2(BANK);
    localparam int SW = (NB > 1) ? $clog2(NB) : 1;

    logic [SW-1:0] s1, s2;
    logic [W-1:0]  q2 [NB];
    for (genvar b = 0; b < NB; b++) begin : bank
        localparam int BD = (b == NB - 1) ? DEPTH - b * BANK : BANK;
        localparam int BA = $clog2(BD);
        (* ram_style = "block" *) logic [W-1:0] mem [BD];
        logic [W-1:0] q1;
        always_ff @(posedge clk) begin
            if (we && 32'(wa) >> LB == b) mem[BA'(wa)] <= wd;
            if (re) q1 <= mem[BA'(ra)];
            q2[b] <= q1;
        end
    end
    always_ff @(posedge clk) begin
        if (re) s1 <= SW'(32'(ra) >> LB);
        s2 <= s1;
        q  <= q2[s2];
    end
    initial assert (2 ** LB == BANK && AW > 1) else $error("bram_sdp: BANK must be a power of two");
endmodule
