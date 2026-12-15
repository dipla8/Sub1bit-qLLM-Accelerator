// U1 sign_addtree: FINAL PLAN stage b (GEMV#1), one V row at a time.
//
//   z_k = sum over the row's beats, sum over lanes l of  (sign_l ? -x_l : x_l) << sh[group(l)]
//
// A V row of IN inputs arrives as IN/LANES consecutive beats; s_last marks the row's final beat.
// Lane l of a beat is s_x[l*XW +: XW] (signed). sign bit 1 = -1. Lanes are symmetric
// (|x| <= 2^(XW-1)-1, FORMATS.md), so the conditional negate never overflows.
// Formats (hw/golden/FORMATS.md):
//   F16: XW 16, GROUP = LANES, DZ 0 (s_sh ignored)
//   F8X: XW 8,  GROUP 32,     DZ 8: lanes are summed per group of 32 first (narrow adders),
//        then each group sum is shifted left by its sh (0..DZ, SHW bits per group) and added across groups.
// Integer adds are exact and associative, so z equals lowrank_golden's  V . qw  bit for bit.
//
// Pipeline: negate (1) | group trees (log2 GROUP) | align (1) | top tree (log2 LANES/GROUP) | word accumulator -> FIFO
// Latency: z is on m_* LAT = 3 + log2(LANES) cycles after the row's final beat is accepted (12 for LANES = 512).
// II = 1 beat per cycle. s_ready only drops when FIFO_DEPTH rows (in the FIFO + in flight) are waiting.
module sign_addtree #(
    parameter int LANES      = 512,
    parameter int XW         = 16,
    parameter int GROUP      = 512,
    parameter int DZ         = 0,
    parameter int SHW        = 1,
    parameter int ZW         = 30,
    parameter int FIFO_DEPTH = 16
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         s_valid,
    output logic                         s_ready,
    input  logic [LANES-1:0]             s_sign,
    input  logic [LANES*XW-1:0]          s_x,
    input  logic [(LANES/GROUP)*SHW-1:0] s_sh,
    input  logic                         s_last,
    output logic                         m_valid,
    input  logic                         m_ready,
    output logic signed [ZW-1:0]         m_z
);
    localparam int NG  = LANES / GROUP;
    localparam int LG1 = $clog2(GROUP);
    localparam int LG2 = $clog2(NG);
    localparam int GW  = XW + LG1;          // group sum width
    localparam int AW  = GW + DZ;           // aligned group sum width
    localparam int TW  = AW + LG2;          // beat total width
    localparam int PL  = 2 + LG1 + LG2;     // cycles from an accepted beat to its total
    localparam int CW  = $clog2(FIFO_DEPTH + 1);

    logic accept;
    assign accept = s_valid && s_ready;

    // ---- stage 0: conditional negate
    logic [LANES*XW-1:0] neg;
    always_ff @(posedge clk)
        for (int l = 0; l < LANES; l++)
            neg[l*XW +: XW] <= s_sign[l] ? -s_x[l*XW +: XW] : s_x[l*XW +: XW];

    // ---- group trees (log2 GROUP levels)
    logic signed [GW-1:0] gsum [NG];
    for (genvar g = 0; g < NG; g++) begin : grp
        addtree_pipe #(.N(GROUP), .W(XW)) u_tree (
            .clk(clk), .in(neg[g*GROUP*XW +: GROUP*XW]), .out(gsum[g]));
    end

    // group shifts travel alongside: registered with the negate stage, then LG1 more cycles
    logic [NG*SHW-1:0] sh_d [LG1+1];
    always_ff @(posedge clk) begin
        sh_d[0] <= s_sh;
        for (int i = 1; i <= LG1; i++) sh_d[i] <= sh_d[i-1];
    end

    // ---- align (1 cycle)
    logic [NG*AW-1:0] aligned;
    if (DZ == 0) begin : g_noshift
        always_ff @(posedge clk)
            for (int g = 0; g < NG; g++) aligned[g*AW +: AW] <= gsum[g];
        wire unused_sh = ^sh_d[LG1];
    end else begin : g_shift
        always_ff @(posedge clk)
            for (int g = 0; g < NG; g++)
                aligned[g*AW +: AW] <= AW'(gsum[g]) <<< sh_d[LG1][g*SHW +: SHW];
    end

    // ---- top tree across groups (log2 NG levels)
    logic signed [TW-1:0] tot;
    addtree_pipe #(.N(NG), .W(AW)) u_top (.clk(clk), .in(aligned), .out(tot));

    // ---- word accumulator: one z per row
    logic [PL-1:0]        vpipe, lpipe;
    logic                 first;
    logic signed [ZW-1:0] acc, acc_next;
    assign acc_next = (first ? '0 : acc) + ZW'(tot);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vpipe <= '0;
            lpipe <= '0;
            first <= 1'b1;
        end else begin
            vpipe <= {vpipe[PL-2:0], accept};
            lpipe <= {lpipe[PL-2:0], accept && s_last};
            if (vpipe[PL-1]) first <= lpipe[PL-1];
        end
        if (vpipe[PL-1]) acc <= acc_next;
    end

    // ---- output FIFO + credit check (s_ready depends on registers only)
    logic          fifo_wr, fifo_rdy;
    logic [CW-1:0] fifo_cnt, inflight;
    assign fifo_wr = vpipe[PL-1] && lpipe[PL-1];

    sync_fifo #(.W(ZW), .DEPTH(FIFO_DEPTH)) u_fifo (
        .clk(clk), .rst_n(rst_n),
        .s_valid(fifo_wr), .s_ready(fifo_rdy), .s_data(acc_next),
        .m_valid(m_valid), .m_ready(m_ready), .m_data(m_z), .count(fifo_cnt));

    always_ff @(posedge clk) begin
        if (!rst_n) inflight <= '0;
        else        inflight <= inflight + CW'(accept && s_last) - CW'(fifo_wr);
        if (rst_n && fifo_wr && !fifo_rdy) $error("sign_addtree: z FIFO overflow");
    end
    assign s_ready = (fifo_cnt + inflight) < CW'(FIFO_DEPTH);
endmodule
