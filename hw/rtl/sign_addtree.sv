// U1 sign_addtree: both sign GEMVs of a slice on one adder tree, one weight word (LANES signs) per cycle.
//
//   V word (s_u = 0):  z    = sum over the row's words, sum over lanes l of  (sign_l ? -x_l : x_l) << sh[group(l)]
//   U word (s_u = 1):  y[g] = sum over the row's words, sum over i of        (sign_(g*GL+i) ? -z_i : z_i)
//
// The LANES lanes are NG groups of GL. A V row uses all of them for one z. In a U word every group works on its own row
// of U, so NG outputs are summed at once, and all groups see the same GL z values. So a U row only has to be
// padded to a multiple of GL ranks, and no partial sums are stored besides the NG running ones.
// There is no x / z choice in front of the tree (it would cost 15k LUTs): s_x carries the lanes' low XW bits for both
// kinds of words (for U: the low bits of z_i in lane i of every group), s_zh the high bits of the GL z values. The high
// bits of a lane are s_zh for U words and copies of x's sign bit for V words, which needs only the registers' set input.
// s_last marks the final word of a row (V) or of NG rows (U). sign bit 1 = -1. Unused lanes: value 0, any sign.
// Formats (hw/golden/FORMATS.md): F16 = XW 16, DZ 0 (s_sh ignored); F8X = XW 8, DZ 8: the x groups are shifted left by
// their sh (0..DZ) before they are added up. Integer adds are exact, so z and y equal lowrank_golden's bit for bit.
//
// Negation is split: the lanes are inverted in front of the first adders (one LUT per bit for both) and the number of
// inverted lanes is added to the group's sum.
// Pipeline: input registers | high bits | group trees (log2 GL) | + inverted lanes | shift (DZ > 0 only) |
//           V: top tree (log2 NG) | word accumulator -> z        U: word accumulators -> FIFO -> y
// Latency from a row's final word: z LATZ = 13 cycles, y LATY = 9 (LANES 512, GL 32); one more each when DZ > 0.
// II = 1. z has no back-pressure. s_ready only drops for U words, when FD output beats (in the FIFO + in flight) wait.
module sign_addtree #(
    parameter int LANES = 512,
    parameter int GL    = 32,
    parameter int XW    = 16,
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int ZW    = 30,
    parameter int YW    = 40,
    parameter int FD    = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      s_valid,
    output logic                      s_ready,
    input  logic                      s_u,
    input  logic                      s_last,
    input  logic [LANES-1:0]          s_sign,
    input  logic [LANES*XW-1:0]       s_x,
    input  logic [(LANES/GL)*SHW-1:0] s_sh,
    input  logic [GL*(ZW-XW)-1:0]     s_zh,
    output logic                      z_valid,
    output logic signed [ZW-1:0]      z,
    output logic                      y_valid,
    input  logic                      y_ready,
    output logic [(LANES/GL)*YW-1:0]  y
);
    localparam int NG  = LANES / GL;
    localparam int LG1 = $clog2(GL);
    localparam int LG2 = $clog2(NG);
    localparam int GW  = ZW + LG1;                 // group sum
    localparam int VW  = XW + LG1 + DZ;            // group sum of a V word, shifted
    localparam int SS  = (DZ > 0) ? 1 : 0;         // shift stage
    localparam int PC  = 2 + LG1 + 1 + SS;         // cycles from an accepted word to its finished group sums
    localparam int PZ  = PC + LG2;                 // ... to the V word's total
    localparam int CW  = $clog2(FD + 1);

    initial assert (GL == 32 && NG * GL == LANES) else $error("sign_addtree: unsupported parameters");

    logic accept;
    assign accept = s_valid && s_ready;

    // ---- input registers, then the high bits
    localparam int HW = ZW - XW;
    logic [LANES*XW-1:0] xa;
    logic [GL*HW-1:0]    zha;                      // 0 for V words
    logic [LANES-1:0]    xsa, sga, sgb;            // xsa: V word and x negative
    logic [LANES*ZW-1:0] in;
    always_ff @(posedge clk) begin
        xa  <= s_x;
        sga <= s_sign;
        sgb <= sga;
        if (!s_u) zha <= '0;
        else      zha <= s_zh;
        for (int l = 0; l < LANES; l++) xsa[l] <= s_x[l*XW + XW-1] && !s_u;
    end
    for (genvar l = 0; l < LANES; l++) begin : ln
        always_ff @(posedge clk) begin
            in[l*ZW +: XW] <= xa[l*XW +: XW];
            if (xsa[l]) in[l*ZW + XW +: HW] <= '1;
            else        in[l*ZW + XW +: HW] <= zha[(l % GL)*HW +: HW];
        end
    end

    // ---- group trees
    logic [NG*GW-1:0] fin;                          // finished group sums
    logic [NG*SHW-1:0] shd [PC-1];
    always_ff @(posedge clk) begin
        shd[0] <= s_sh;
        for (int i = 1; i < PC - 1; i++) shd[i] <= shd[i-1];
    end
    for (genvar g = 0; g < NG; g++) begin : grp
        logic [(GL/2)*(ZW+1)-1:0] l1;
        for (genvar i = 0; i < GL / 2; i++) begin : ad
            logic signed [ZW-1:0] a, b;
            assign a = in[(g*GL + 2*i)*ZW +: ZW]     ^ {ZW{sgb[g*GL + 2*i]}};
            assign b = in[(g*GL + 2*i + 1)*ZW +: ZW] ^ {ZW{sgb[g*GL + 2*i + 1]}};
            always_ff @(posedge clk) l1[i*(ZW+1) +: ZW+1] <= (ZW+1)'(a) + (ZW+1)'(b);
        end
        logic signed [GW-1:0] gs, gf;
        addtree_pipe #(.N(GL / 2), .W(ZW + 1)) u_tree (.clk(clk), .in(l1), .out(gs));

        // number of inverted lanes: 6-bit counts, then two adds, then in step with gs (5 cycles after sgb)
        logic [2:0] n1 [6];
        logic [4:0] n2 [2];
        logic [5:0] n3, n4, n5;
        logic [35:0] sgx;
        assign sgx = 36'(sgb[g*GL +: GL]);
        always_ff @(posedge clk) begin
            for (int k = 0; k < 6; k++)
                n1[k] <= 3'(sgx[6*k]) + 3'(sgx[6*k+1]) + 3'(sgx[6*k+2]) + 3'(sgx[6*k+3]) + 3'(sgx[6*k+4]) + 3'(sgx[6*k+5]);
            n2[0] <= 5'(n1[0]) + 5'(n1[1]) + 5'(n1[2]);
            n2[1] <= 5'(n1[3]) + 5'(n1[4]) + 5'(n1[5]);
            n3 <= 6'(n2[0]) + 6'(n2[1]);
            n4 <= n3;
            n5 <= n4;
            gf <= gs + $signed(GW'(n5));
        end
        if (DZ == 0) begin : g_noshift
            assign fin[g*GW +: GW] = gf;
        end else begin : g_shift                    // U words come with sh = 0
            logic signed [GW-1:0] gsh;
            always_ff @(posedge clk) gsh <= gf <<< shd[PC-2][g*SHW +: SHW];
            assign fin[g*GW +: GW] = gsh;
        end
    end
    wire unused_sh = ^shd[PC-2];

    // ---- flags in step with the data
    logic [PZ-1:0] vp, lp;                          // a V word is there / it is its row's last
    logic [PC-1:0] up, ulp;                         // the same for U
    always_ff @(posedge clk)
        if (!rst_n) begin
            vp  <= '0;
            lp  <= '0;
            up  <= '0;
            ulp <= '0;
        end else begin
            vp  <= {vp[PZ-2:0], accept && !s_u};
            lp  <= {lp[PZ-2:0], accept && !s_u && s_last};
            up  <= {up[PC-2:0], accept && s_u};
            ulp <= {ulp[PC-2:0], accept && s_u && s_last};
        end

    // ---- V: top tree over the groups, then one word accumulator
    logic [NG*VW-1:0]          vin;
    logic signed [VW+LG2-1:0]  tot;
    logic                      zfirst;
    logic signed [ZW-1:0]      zacc;
    for (genvar g = 0; g < NG; g++) begin : vg
        assign vin[g*VW +: VW] = fin[g*GW +: VW];
    end
    addtree_pipe #(.N(NG), .W(VW)) u_top (.clk(clk), .in(vin), .out(tot));
    always_ff @(posedge clk) begin
        if (vp[PZ-1]) zacc <= (zfirst ? '0 : zacc) + ZW'(tot);
        if (!rst_n) begin
            zfirst  <= 1'b1;
            z_valid <= 1'b0;
        end else begin
            if (vp[PZ-1]) zfirst <= lp[PZ-1];
            z_valid <= lp[PZ-1];
        end
    end
    assign z = zacc;

    // ---- U: a word accumulator per group, then the output FIFO with a credit check
    logic             yfirst, wr, wr_rdy;
    logic [NG*YW-1:0] yacc, ynext;
    logic [CW-1:0]    cnt, inflight;
    for (genvar g = 0; g < NG; g++) begin : ug
        assign ynext[g*YW +: YW] = (yfirst ? '0 : yacc[g*YW +: YW]) + YW'($signed(fin[g*GW +: GW]));
    end
    assign wr = ulp[PC-1];
    always_ff @(posedge clk) begin
        if (up[PC-1]) yacc <= ynext;
        if (!rst_n) begin
            yfirst   <= 1'b1;
            inflight <= '0;
        end else begin
            if (up[PC-1]) yfirst <= ulp[PC-1];
            inflight <= inflight + CW'(accept && s_u && s_last) - CW'(wr);
        end
        if (rst_n && wr && !wr_rdy) $error("sign_addtree: y FIFO overflow");
    end
    sync_fifo #(.W(NG * YW), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(wr), .s_ready(wr_rdy), .s_data(ynext),
        .m_valid(y_valid), .m_ready(y_ready), .m_data(y), .count(cnt));
    assign s_ready = !s_u || (cnt + inflight) < CW'(FD);
endmodule
