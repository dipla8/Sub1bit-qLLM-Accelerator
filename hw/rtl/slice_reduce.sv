// L6 slice_reduce: the cross-slice sum of a linear's partial outputs (FINAL PLAN step 3: one slice per DDR
// channel, split along the rank dimension). Every slice's y word holds exact integer partial sums over its own
// ranks, so the sum of the NS words is the full-rank y, bit for bit; stage e (out_conv) then runs once on it.
//   s_* : one y word per slice (LANES lanes of YW bits, signed) and its e_z; a word is taken from all NS slices
//         together (s_ready[s] is high only when every slice has a word), and the e_z values must agree (they come
//         from the same x; checked by an assertion)
//   m_* : OL lanes of the (YW + log2 NS)-bit sum per beat, LANES/OL beats per word, plus e_z
// On a chip the sum is serialized to OL lanes per beat because it models the SLR crossings: OL * 4 * 40 bits per
// cycle instead of a full 20,480-bit word per slice.
// Latency: the first beat of a word is on m_* 3 cycles after the word is taken. II = LANES/OL beats per word
// (the next word is taken in the cycle the last beat issues). Asserted by tb/slice_reduce.
module slice_reduce #(
    parameter int NS    = 4,
    parameter int LANES = 512,
    parameter int YW    = 40,
    parameter int OL    = 32,
    parameter int EW    = 12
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
    localparam int FD  = 4;
    localparam int CW  = $clog2(FD + 1);

    logic [NS*LANES*YW-1:0] ycap;
    logic signed [EW-1:0]   ezc, ez1;
    logic                   hold, take, issue, last, o1v, fifo_rdy;
    logic [CBW-1:0]         c;
    logic [CW-1:0]          fcnt, inflight;
    logic [OL*OW-1:0]       o1;

    assign issue   = hold && (fcnt + inflight) < CW'(FD);
    assign last    = c == CBW'(NBW - 1);
    assign take    = (&s_valid) && (!hold || (issue && last));
    assign s_ready = {NS{take}};

    for (genvar l = 0; l < OL; l++) begin : ln
        logic signed [OW-1:0] sum;
        always_comb begin
            sum = '0;
            for (int s = 0; s < NS; s++)
                sum = sum + OW'($signed(ycap[(s * LANES + 32'(c) * OL + l) * YW +: YW]));
        end
        always_ff @(posedge clk) if (issue) o1[l*OW +: OW] <= sum;
    end

    sync_fifo #(.W(OL * OW + EW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(o1v), .s_ready(fifo_rdy), .s_data({o1, ez1}),
        .m_valid, .m_ready, .m_data({m_y, m_ez}), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (take) begin
            ycap <= s_y;
            ezc  <= s_ez[EW-1:0];
        end
        if (issue) ez1 <= ezc;                 // travels with the beat: ezc already holds the next word's e_z
        if (!rst_n) begin
            hold     <= 1'b0;
            c        <= '0;
            o1v      <= 1'b0;
            inflight <= '0;
        end else begin
            o1v      <= issue;
            inflight <= inflight + CW'(issue) - CW'(o1v);
            if (issue) c <= last ? '0 : c + CBW'(1);
            if (take) hold <= 1'b1;
            else if (issue && last) hold <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (o1v && !fifo_rdy) $error("slice_reduce: output FIFO overflow");
        if (take)
            for (int s = 1; s < NS; s++)
                if (s_ez[s*EW +: EW] != s_ez[EW-1:0]) $error("slice_reduce: slices disagree on e_z");
    end
endmodule
