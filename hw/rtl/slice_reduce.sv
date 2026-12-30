// L6 slice_reduce: the cross-slice sum of a linear's partial outputs (FINAL PLAN step 3: the ranks are split over the
// slices). Every slice's y beat holds exact integer partial sums over its own ranks, so the sum of the NS beats is the
// full-rank y, bit for bit; stage e (out_conv) then runs once on it.
//   s_* : one beat per slice (IL lanes of YW bits, signed) and its e_z. The slices need not be in step; beat k of every
//         slice goes into sum k. The e_z values must agree (they come from the same x; checked by an assertion)
//   m_* : two beats of sums side by side (2 IL lanes of OW bits) plus e_z. OW = 42 holds every full-rank y (FORMATS.md 5)
// The slices sit on different dies (SLRs), so no signal goes to or from more than one of them within a cycle:
//   at each slice    a beat goes through XL registers (the die crossing)
//   in the middle    one FIFO per slice; a beat is taken from all NS together and summed in log2(NS) steps
//   back             "taken" returns through XL registers as a credit, so a slice never sends more than fits
// Latency: XL + log2(NS) + 2 cycles from the second beat of a pair to m_*. II = 1 beat per cycle.
module slice_reduce #(
    parameter int NS = 4,
    parameter int IL = 16,
    parameter int YW = 40,
    parameter int OW = 42,
    parameter int EW = 12,
    parameter int XL = 3
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic [NS-1:0]           s_valid,
    output logic [NS-1:0]           s_ready,
    input  logic [NS*IL*YW-1:0]     s_y,
    input  logic [NS*EW-1:0]        s_ez,
    output logic                    m_valid,
    input  logic                    m_ready,
    output logic [2*IL*OW-1:0]      m_y,
    output logic signed [EW-1:0]    m_ez
);
    localparam int LG  = $clog2(NS);
    localparam int TW  = YW + LG;
    localparam int SFD = 16;                       // beats per slice FIFO: covers the credit loop, 2 XL + 4 cycles
    localparam int SCW = $clog2(SFD + 1);
    localparam int FD  = 8;                        // output FIFO (pairs)
    localparam int CW  = $clog2(FD + 1);
    localparam int UW  = $clog2(2 * FD + 1);

    initial assert (SFD >= 2 * XL + 4 && (1 << LG) == NS) else $error("slice_reduce: unsupported parameters");

    logic             pop;
    logic [NS-1:0]    fv, frdy;
    logic [IL*YW-1:0] fy [NS];
    logic [EW-1:0]    fe [NS];

    for (genvar s = 0; s < NS; s++) begin : sl
        // ---------------- at the slice
        logic                issue;
        logic [SCW-1:0]      used;                 // beats sent and not yet known to be taken
        (* shreg_extract = "no" *) logic [XL-1:0]       bv, cr;    // real registers: they cross between the dies
        (* shreg_extract = "no" *) logic [IL*YW+EW-1:0] bd [XL];
        assign s_ready[s] = used != SCW'(SFD);
        assign issue      = s_valid[s] && s_ready[s];
        always_ff @(posedge clk) begin
            bd[0] <= {s_ez[s*EW +: EW], s_y[s*IL*YW +: IL*YW]};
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
        sync_fifo #(.W(IL * YW + EW), .DEPTH(SFD)) u_sf (
            .clk, .rst_n, .s_valid(bv[XL-1]), .s_ready(frdy[s]), .s_data(bd[XL-1]),
            .m_valid(fv[s]), .m_ready(pop), .m_data({fe[s], fy[s]}), .count(unused_cnt)
        );
        wire unused_ok = &{1'b0, unused_cnt};
        always_ff @(posedge clk) begin
            if (rst_n && bv[XL-1] && !frdy[s]) $error("slice_reduce: slice FIFO overflow");
            if (rst_n && pop && fe[s] != fe[0]) $error("slice_reduce: slices disagree on e_z");
        end
    end

    // ---------------------------------------------------------------- sum, then pairs of beats
    logic [UW-1:0]     held;                       // beats popped and not yet out
    logic              tv;                         // tot is valid, with its e_z te
    logic [EW-1:0]     te;
    logic [IL*OW-1:0]  tot, lo;
    logic              half, wr, fifo_rdy;
    logic [CW-1:0]     unused_fcnt;
    assign pop = (&fv) && held < UW'(2 * FD);
    for (genvar l = 0; l < IL; l++) begin : add
        logic [NS*YW-1:0]     in;
        /* verilator lint_off UNUSEDSIGNAL */
        logic signed [TW-1:0] sum;                 // NS 8: more bits than a full-rank y can need
        /* verilator lint_on UNUSEDSIGNAL */
        for (genvar s = 0; s < NS; s++) begin : i
            assign in[s*YW +: YW] = fy[s][l*YW +: YW];
        end
        addtree_pipe #(.N(NS), .W(YW)) u_t (.clk(clk), .in(in), .out(sum));
        assign tot[l*OW +: OW] = OW'(sum);
    end
    if (LG == 0) begin : g_one
        assign tv = pop;
        assign te = fe[0];
    end else begin : g_pipe                        // in step with the adder trees
        logic [LG-1:0] vp;
        logic [EW-1:0] ep [LG];
        always_ff @(posedge clk) begin
            vp    <= rst_n ? LG'({vp, pop}) : '0;
            ep[0] <= fe[0];
            for (int i = 1; i < LG; i++) ep[i] <= ep[i-1];
        end
        assign tv = vp[LG-1];
        assign te = ep[LG-1];
    end
    assign wr = tv && half;
    always_ff @(posedge clk) begin
        if (tv && !half) lo <= tot;
        if (!rst_n) begin
            half <= 1'b0;
            held <= '0;
        end else begin
            half <= half ^ tv;
            held <= held + UW'(pop) - ((m_valid && m_ready) ? UW'(2) : UW'(0));
        end
        if (rst_n && wr && !fifo_rdy) $error("slice_reduce: output FIFO overflow");
    end
    sync_fifo #(.W(2 * IL * OW + EW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(wr), .s_ready(fifo_rdy), .s_data({te, tot, lo}),
        .m_valid, .m_ready, .m_data({m_ez, m_y}), .count(unused_fcnt)
    );
    wire unused_ok = &{1'b0, unused_fcnt};
endmodule
