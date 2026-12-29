// L6 slice_reduce: the cross-slice sum of a linear's partial outputs (FINAL PLAN step 3: one slice per DDR
// channel, split along the rank dimension). Every slice's y word holds exact integer partial sums over its own
// ranks, so the sum of the NS words is the full-rank y, bit for bit; stage e (out_conv) then runs once on it.
//   s_* : one y word per slice (LANES lanes of YW bits, signed) and its e_z. A slice holds its word until s_ready
//         (sign_accum does), so nothing is copied here. The slices need not be in step; word k of every slice goes into
//         sum k. The e_z values must agree (they come from the same x; checked by an assertion)
//   m_* : OL lanes of the (YW + log2 NS)-bit sum per beat, LANES/OL beats per word, plus e_z
// The slices sit on different dies (SLRs), so no signal goes to or from more than one of them within a cycle:
//   at each slice    a counter picks OL lanes per beat; the beat goes through XL registers (the die crossing)
//   in the middle    one FIFO per slice; a beat is taken from all NS together and summed in 2 steps
//   back             "taken" returns through XL registers as a credit, so a slice never sends more than fits
// Latency: the first beat of a word is on m_* XL + 4 cycles after the word is there. II = LANES/OL beats per word.
// Asserted by tb/slice_reduce.
module slice_reduce #(
    parameter int NS    = 4,
    parameter int LANES = 512,
    parameter int YW    = 40,
    parameter int OL    = 32,
    parameter int EW    = 12,
    parameter int XL    = 3
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic [NS-1:0]              s_valid,
    output logic [NS-1:0]              s_ready,
    input  logic [NS*LANES*YW-1:0]     s_y,
    input  logic [NS*EW-1:0]           s_ez,
    output logic                       m_valid,
    input  logic                       m_ready,
    output logic [OL*(YW+$clog2(NS))-1:0] m_y,
    output logic signed [EW-1:0]       m_ez
);
    localparam int OW  = YW + $clog2(NS);
    localparam int NBW = LANES / OL;
    localparam int CBW = (NBW > 1) ? $clog2(NBW) : 1;
    localparam int SFD = 16;                       // beats per slice FIFO: covers the credit loop, 2 XL + 4 cycles
    localparam int SCW = $clog2(SFD + 1);
    localparam int FD  = 8;
    localparam int CW  = $clog2(FD + 1);
    localparam int GL  = 4;                        // lanes per copy of the beat counter

    initial assert (SFD >= 2 * XL + 4 && NS == 4 && OL % GL == 0) else $error("slice_reduce: unsupported parameters");

    logic                pop;
    logic [NS-1:0]       fv, frdy;
    logic [OL*YW-1:0]    fy [NS];
    logic [EW-1:0]       fe [NS];

    for (genvar s = 0; s < NS; s++) begin : sl
        // ---------------- at the slice
        logic                issue, last;
        logic [CBW-1:0]      c, c_nxt;
        logic [SCW-1:0]      used;                 // beats sent and not yet known to be taken
        logic [XL-1:0]       bv, cr;
        logic [OL*YW+EW-1:0] bd [XL];
        assign issue      = s_valid[s] && used != SCW'(SFD);
        assign last       = c == CBW'(NBW - 1);
        assign c_nxt      = !rst_n ? '0 : !issue ? c : last ? '0 : c + CBW'(1);
        assign s_ready[s] = issue && last;
        for (genvar g = 0; g < OL / GL; g++) begin : cg
            (* keep = "true" *) logic [CBW-1:0] gc;
            always_ff @(posedge clk) gc <= c_nxt;
            for (genvar l = g * GL; l < (g + 1) * GL; l++) begin : ln
                logic [YW-1:0] opt [NBW];          // beat c: an NBW:1 mux with constant inputs
                for (genvar b = 0; b < NBW; b++) begin : bt
                    assign opt[b] = s_y[(s * LANES + b * OL + l) * YW +: YW];
                end
                always_ff @(posedge clk) bd[0][l*YW +: YW] <= opt[gc];
            end
        end
        always_ff @(posedge clk) begin
            c                     <= c_nxt;
            bd[0][OL*YW +: EW]    <= s_ez[s*EW +: EW];
            for (int i = 1; i < XL; i++) bd[i] <= bd[i-1];
            if (!rst_n) begin
                bv   <= '0;
                cr   <= '0;
                used <= '0;
            end else begin
                bv   <= {bv[XL-2:0], issue};
                cr   <= {cr[XL-2:0], pop};
                used <= used + SCW'(issue) - SCW'(cr[XL-1]);
            end
        end

        // ---------------- in the middle
        logic [SCW-1:0] unused_cnt;
        sync_fifo #(.W(OL * YW + EW), .DEPTH(SFD)) u_sf (
            .clk, .rst_n, .s_valid(bv[XL-1]), .s_ready(frdy[s]), .s_data(bd[XL-1]),
            .m_valid(fv[s]), .m_ready(pop), .m_data({fe[s], fy[s]}), .count(unused_cnt)
        );
        wire unused_ok = &{1'b0, unused_cnt};
    end

    // ---------------------------------------------------------------- sum: pairs, then the total
    logic [CW-1:0]        fcnt;
    logic                 v1, v2, fifo_rdy;
    logic [EW-1:0]        e1, e2;
    logic [OL*OW-1:0]     tot;
    assign pop = (&fv) && (fcnt + CW'(v1) + CW'(v2)) < CW'(FD);
    for (genvar l = 0; l < OL; l++) begin : add
        logic signed [YW:0] p01, p23;
        always_ff @(posedge clk) begin
            p01 <= (YW+1)'($signed(fy[0][l*YW +: YW])) + (YW+1)'($signed(fy[1][l*YW +: YW]));
            p23 <= (YW+1)'($signed(fy[2][l*YW +: YW])) + (YW+1)'($signed(fy[3][l*YW +: YW]));
            tot[l*OW +: OW] <= OW'(p01) + OW'(p23);
        end
    end
    always_ff @(posedge clk) begin
        e1 <= fe[0];
        e2 <= e1;
        if (!rst_n) {v1, v2} <= '0;
        else        {v1, v2} <= {pop, v1};
    end
    sync_fifo #(.W(OL * OW + EW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(v2), .s_ready(fifo_rdy), .s_data({tot, e2}),
        .m_valid, .m_ready, .m_data({m_y, m_ez}), .count(fcnt)
    );

    for (genvar s = 0; s < NS; s++) begin : chk
        always_ff @(posedge clk) begin
            if (rst_n && sl[s].bv[XL-1] && !frdy[s]) $error("slice_reduce: slice FIFO overflow");
            if (rst_n && pop && fe[s] != fe[0]) $error("slice_reduce: slices disagree on e_z");
        end
    end
    always_ff @(posedge clk) if (rst_n && v2 && !fifo_rdy) $error("slice_reduce: output FIFO overflow");
endmodule
