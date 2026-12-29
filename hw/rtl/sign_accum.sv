// U2 sign_accum: FINAL PLAN stage d (GEMV#2), one U column at a time.
//
//   y[j] += (u_jk ? -z_k : z_k)        for the OUT = NW*LANES outputs j
//
// A U column k arrives as NW consecutive beats. Beat w carries the signs of outputs w*LANES .. w*LANES+LANES-1
// (sign bit 1 = -1) and the column's z_k (same value on all NW beats). s_first is held on the beats of the
// first column (accumulators are overwritten, not added to); s_last is held on the beats of the final column.
// After the final column, the NW result words are read out on m_* (word w = outputs w*LANES.., lane l at
// m_y[l*ACCW +: ACCW], signed), and s_ready stays low until the read-out ends.
// Runtime size: s_wlast = words per column - 1 (0 .. NW-1), held on all beats of a linear; NW is the maximum.
// +-z is computed once per beat and shared by all lanes: per lane this is a 2:1 mux and an ACCW-bit adder.
// The read-modify-write of acc[w] happens in one cycle, so back-to-back beats never hazard, even with NW = 1.
// Widths: ACCW from FORMATS.md section 5 (40 per slice covers Qwen3-1.7B and 4B).
//
// Latency: the first result word is on m_* 2 cycles after the final beat is accepted.
// II = 1 beat per cycle while accumulating; read-out takes NW cycles when m_ready is held high.
module sign_accum #(
    parameter int LANES = 512,
    parameter int ZW    = 30,
    parameter int ACCW  = 40,
    parameter int NW    = 4
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    s_valid,
    output logic                    s_ready,
    input  logic [LANES-1:0]        s_sign,
    input  logic signed [ZW-1:0]    s_z,
    input  logic                    s_first,
    input  logic                    s_last,
    input  logic [(NW > 1 ? $clog2(NW) : 1)-1:0] s_wlast,
    output logic                    m_valid,
    input  logic                    m_ready,
    output logic [LANES*ACCW-1:0]   m_y
);
    localparam int WW = (NW > 1) ? $clog2(NW) : 1;

    logic accept;
    assign accept = s_valid && s_ready;

    logic [WW-1:0] w_in;              // word index of the next accepted beat

    // stage 1 registers
    logic                    v1, end1;
    logic [WW-1:0]           wl1, rdl;
    logic [LANES-1:0]        sg1;

    logic                    lock, rd_active;
    logic [WW-1:0]           rd_w, rd_nxt;

    always_ff @(posedge clk) begin
        sg1  <= s_sign;
        wl1  <= s_wlast;
        end1 <= s_last && (w_in == s_wlast);
        if (!rst_n) begin
            v1        <= 1'b0;
            w_in      <= '0;
            lock      <= 1'b0;
            rd_active <= 1'b0;
        end else begin
            v1 <= accept;
            if (accept) begin
                w_in <= (w_in == s_wlast) ? '0 : w_in + WW'(1);
                if (s_last && w_in == s_wlast) lock <= 1'b1;
            end
            if (v1 && end1) begin
                rd_active <= 1'b1;
                rdl       <= wl1;
            end else if (rd_active && m_ready && rd_w == rdl) begin
                rd_active <= 1'b0;
                lock      <= 1'b0;
            end
        end
    end

    always_comb begin
        rd_nxt = rd_w;
        if (!rst_n || (v1 && end1))                       rd_nxt = '0;
        else if (rd_active && m_ready && rd_w != rdl)     rd_nxt = rd_w + WW'(1);
    end
    always_ff @(posedge clk) rd_w <= rd_nxt;

    // one NW-deep accumulator memory per lane (LUTRAM-shaped: 1 write port at gw, 2 async reads at gw / gr). The lanes
    // take a large area and the address alone has 61,440 loads at 512 lanes, too many for one register at 300 MHz. So
    // every GL lanes have their own copy of the stage 1 and read-out registers (keep: synthesis would merge them again).
    localparam int GL = 16;
    for (genvar g = 0; g < (LANES + GL - 1) / GL; g++) begin : grp
        (* keep = "true" *) logic                   gv, gf;
        (* keep = "true" *) logic [WW-1:0]          gw, gr;
        (* keep = "true" *) logic signed [ACCW-1:0] gp, gn;
        always_ff @(posedge clk) begin
            gv <= rst_n && accept;
            gf <= s_first;
            gw <= w_in;
            gr <= rd_nxt;
            gp <= ACCW'(s_z);
            gn <= -ACCW'(s_z);
        end
        for (genvar l = g * GL; l < LANES && l < (g + 1) * GL; l++) begin : lane
            logic signed [ACCW-1:0] acc [NW];
            always_ff @(posedge clk)
                if (gv) acc[gw] <= (gf ? '0 : acc[gw]) + (sg1[l] ? gn : gp);
            assign m_y[l*ACCW +: ACCW] = acc[gr];
        end
    end

    assign s_ready = !lock;
    assign m_valid = rd_active;
endmodule
