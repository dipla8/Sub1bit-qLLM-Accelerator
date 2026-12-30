// U4 lowrank_slice: FINAL PLAN stages a-d fused for one slice (one memory channel's rank range):
//     y = U . (V . (s_pre . x)) over this slice's Rs ranks. Both GEMVs run on one adder tree (U1 sign_addtree).
//
//   q_* : the quantized input vector from x_feed (stage a, shared by all slices): IN/PL beats of PL lanes, with the
//         linear's shape on every beat and the vector's e_z on the last
//   w_* : the weight words of hw/golden/packer.py (512 bits each), per linear:
//           V by rows:  Rs rows of IN/LANES words              -> z_k, kept in the lane memory (Rs values, nothing else)
//           U by rows:  OUT/NG steps of C = ceil(Rs/GL) words. A step computes NG = 16 outputs, one per group of GL = 32
//                       lanes; its word c holds ranks GL*c .. GL*c+GL-1 of those 16 rows (padding after rank Rs-1)
//   m_* : NG outputs per beat (partial sums over this slice's ranks, YW bits), in order, and the linear's e_z. The
//         cross-slice sum and stage e (slice_reduce, out_conv) come after this unit.
//
// No barrier between V and U: a U word starts as soon as the z values it reads are there, so only the last few ranks'
// z latency can show up as a wait (C < 13 cycles). The next linear's V rows follow the last U word directly.
// Lane memory (LUTRAM, one read port): the low XW bits of everything the tree's lanes can read, x words and z rows, so the
// tree needs no x / z choice. Per bank of PL lanes: [x half 0 | x half 1 | z rows], and 32 entries hold it all for
// Rs <= 256 (8 slices). The x halves are a ping-pong pair: while one feeds the current linear's V rows, the other is
// filled with the next vector; a half is released when the last V row of its linear has been read. The z values are
// collected into rows of GL, then a row is written to all banks at once (x beats wait for that cycle). The high bits of
// the z values are the same in every group, so they are stored once.
// Shapes: IN, OUT, RS are the maxima (buffer sizes). q_cfg = {IN/LANES - 1, OUT/LANES - 1, Rs - 1} of the vector's linear,
// so one slice runs all seven linears of a layer back to back. IN, OUT multiples of LANES.
module lowrank_slice #(
    parameter int IN    = 2048,
    parameter int OUT   = 1024,
    parameter int RS    = 640,
    parameter int LANES = 512,
    parameter int GL    = 32,         // lanes per group = z values per U word
    parameter int XW    = 16,
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int ZW    = 30,
    parameter int YW    = 40,
    parameter int PL    = 32,
    parameter int EW    = 12
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    q_valid,
    output logic                    q_ready,
    input  logic [PL*XW-1:0]        q_q,
    input  logic [SHW-1:0]          q_sh,
    input  logic                    q_last,
    input  logic signed [EW-1:0]    q_ez,
    input  logic [(IN/LANES > 1 ? $clog2(IN/LANES) : 1) + (OUT/LANES > 1 ? $clog2(OUT/LANES) : 1) + $clog2(RS) - 1:0] q_cfg,
    input  logic                    w_valid,
    output logic                    w_ready,
    input  logic [LANES-1:0]        w_data,
    output logic                    m_valid,
    input  logic                    m_ready,
    output logic [(LANES/GL)*YW-1:0] m_y,
    output logic signed [EW-1:0]    m_ez
);
    localparam int NG   = LANES / GL;                      // outputs per beat
    localparam int NWX  = IN / LANES;                      // words per V row
    localparam int NWO  = OUT / LANES;
    localparam int SPW  = LANES / PL;                      // stage-a beats per x word
    localparam int NB   = IN / PL;
    localparam int TW   = $clog2(RS);                      // rank index
    localparam int LGG  = $clog2(GL);
    localparam int ZC   = (RS + GL - 1) / GL;              // z rows = words of a U step
    localparam int CHW  = $clog2(ZC + 1);
    localparam int MD   = 1 << $clog2(2 * NWX + ZC);       // lane memory depth
    localparam int MAW  = $clog2(MD);
    localparam int HW   = ZW - XW;
    localparam int XWW  = (NWX > 1) ? $clog2(NWX) : 1;
    localparam int OWW  = (NWO > 1) ? $clog2(NWO) : 1;
    localparam int OBW  = OWW + LGG;                       // output beat: OUT/NG = (OUT/LANES) * GL
    localparam int BW   = $clog2(NB + 1);
    localparam int IWB  = $clog2(2 * NB);
    localparam int CFW  = XWW + OWW + TW;                  // shape: {wxl, wol, rsl}

    initial begin
        assert (IN % LANES == 0 && OUT % LANES == 0) else $error("lowrank_slice: IN, OUT must be multiples of LANES");
        assert (RS > GL && GL == PL) else $error("lowrank_slice: unsupported parameters");
    end

    // ---------------------------------------------------------------- x halves
    logic [1:0]       loaded;          // per half: holds a complete vector
    logic             wsel, rsel;      // half being written / read by the V rows
    logic             xloaded, q_acc, ld_x;
    logic [BW-1:0]    qb;
    logic [SHW-1:0]   xsh  [2*NB];
    logic [CFW-1:0]   hcfg [2];        // shape of the vector in each half
    logic             ez_push, ez_rdy;
    logic             zr_v;            // a z row is written in this cycle
    assign q_ready = !loaded[wsel] && !ld_x && !zr_v;
    assign q_acc   = q_valid && q_ready;
    assign xloaded = loaded[rsel];
    assign ez_push = q_acc && q_last;

    always_ff @(posedge clk)
        if (q_acc) begin
            xsh[IWB'(32'(wsel) * NB + 32'(qb))] <= q_sh;
            if (q_last) hcfg[wsel] <= q_cfg;
        end

    // ---------------------------------------------------------------- weight word parser
    logic           inU;                    // V rows, then U
    logic [TW-1:0]  rk;                     // V: rank
    logic [XWW-1:0] wv;                     // V: word of the row
    logic [OBW-1:0] ob;                     // U: output beat (step)
    logic [CHW-1:0] ch;                     // U: word of the step

    // the current linear's shape: taken from its x half when its first word is taken, then held to its last word
    logic           lstart;
    logic [CFW-1:0] cur_cfg, cfg;
    logic [XWW-1:0] c_wxl;
    logic [OWW-1:0] c_wol;
    logic [TW-1:0]  c_rsl;
    logic [CHW-1:0] c_chl;                  // last chunk
    assign lstart = !inU && rk == '0 && wv == '0;
    assign cfg    = lstart ? hcfg[rsel] : cur_cfg;
    assign {c_wxl, c_wol, c_rsl} = cfg;
    assign c_chl  = CHW'(c_rsl >> LGG);

    logic v_acc, u_acc, v_end, u_end, t_ready, z_ok;
    logic row_end, step_end;
    assign row_end  = wv == c_wxl;
    assign step_end = ch == c_chl;
    assign w_ready  = inU ? (t_ready && z_ok) : xloaded;
    assign v_acc    = w_valid && w_ready && !inU;
    assign u_acc    = w_valid && w_ready && inU;
    assign v_end    = v_acc && row_end && rk == c_rsl;
    assign u_end    = u_acc && step_end && ob == {c_wol, LGG'(GL - 1)};

    // ---------------------------------------------------------------- z values: rows of GL, unused lanes 0
    // zn = z values of this linear so far, zcw = rows in the lane memory. Both restart behind the last U word, long before
    // the next linear's first z (at least LATZ cycles later), so one copy of the z rows is enough.
    logic                 z_valid;
    logic signed [ZW-1:0] z;
    logic [TW-1:0]        zn;
    logic [GL*ZW-1:0]     zrow;
    logic [CHW-1:0]       zr_a, zcw;
    always_ff @(posedge clk) begin
        for (int i = 0; i < GL; i++)
            if (z_valid && zn[LGG-1:0] == LGG'(i)) zrow[i*ZW +: ZW] <= z;
            else if (z_valid && zn[LGG-1:0] == '0) zrow[i*ZW +: ZW] <= '0;
        zr_a <= CHW'(zn >> LGG);
        if (!rst_n || u_end) zn <= '0;
        else                 zn <= zn + TW'(z_valid);
        zr_v <= rst_n && z_valid && (zn[LGG-1:0] == '1 || zn == c_rsl);
    end
    assign z_ok = zcw > ch;

    // ---------------------------------------------------------------- lane memory
    logic [PL*XW-1:0]    wd;                     // one write bus for all banks
    logic [GL*HW-1:0]    wdh;
    logic [SPW-1:0]      we;
    logic                wez;
    logic [MAW-1:0]      wa, ra;
    logic [LANES*XW-1:0] a_x;
    logic [GL*HW-1:0]    a_zh;
    logic [NG*SHW-1:0]   a_sh;
    always_ff @(posedge clk) begin
        for (int i = 0; i < GL; i++) begin
            wd[i*XW +: XW]  <= zr_v ? zrow[i*ZW +: XW] : q_q[i*XW +: XW];
            wdh[i*HW +: HW] <= zrow[i*ZW + XW +: HW];
        end
        wa  <= zr_v ? MAW'(2 * NWX + 32'(zr_a)) : MAW'(32'(wsel) * NWX + 32'(qb) / SPW);
        wez <= rst_n && zr_v;
        for (int s = 0; s < SPW; s++) we[s] <= rst_n && (zr_v || (q_acc && 32'(qb) % SPW == s));
    end
    assign ra = inU ? MAW'(2 * NWX + 32'(ch)) : MAW'(32'(rsel) * NWX + 32'(wv));
    for (genvar s = 0; s < SPW; s++) begin : bank
        logic [PL*XW-1:0] mem [MD];
        always_ff @(posedge clk) if (we[s]) mem[wa] <= wd;
        assign a_x[s*PL*XW +: PL*XW] = mem[ra];
    end
    logic [GL*HW-1:0] zhi [MD];                  // same addresses as the banks
    always_ff @(posedge clk) if (wez) zhi[wa] <= wdh;
    assign a_zh = zhi[ra];
    for (genvar g = 0; g < NG; g++) begin : xg
        assign a_sh[g*SHW +: SHW] = (inU || DZ == 0) ? '0 : xsh[IWB'(32'(rsel) * NB + 32'(wv) * SPW + g)];
    end

    sign_addtree #(.LANES(LANES), .GL(GL), .XW(XW), .DZ(DZ), .SHW(SHW), .ZW(ZW), .YW(YW)) u_b (
        .clk, .rst_n,
        .s_valid(w_valid && (inU ? z_ok : xloaded)), .s_ready(t_ready), .s_u(inU), .s_last(inU ? step_end : row_end),
        .s_sign(w_data), .s_x(a_x), .s_sh(a_sh), .s_zh(a_zh),
        .z_valid, .z, .y_valid(m_valid), .y_ready(m_ready), .y(m_y)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            inU     <= 1'b0;
            rk      <= '0;
            wv      <= '0;
            ob      <= '0;
            ch      <= '0;
            zcw     <= '0;
            loaded  <= '0;
            ld_x    <= 1'b0;
            wsel    <= 1'b0;
            rsel    <= 1'b0;
            qb      <= '0;
        end else begin
            if (q_acc) qb <= q_last ? '0 : qb + BW'(1);
            ld_x <= q_acc && q_last;                              // the last beat is on the write bus
            if (ld_x) begin
                loaded[wsel] <= 1'b1;
                wsel         <= !wsel;
            end
            if (v_acc) begin
                if (lstart) cur_cfg <= hcfg[rsel];
                wv <= row_end ? '0 : wv + XWW'(1);
                if (row_end) rk <= (rk == c_rsl) ? '0 : rk + TW'(1);
                if (v_end) begin                                  // last V word read: release this half
                    inU          <= 1'b1;
                    loaded[rsel] <= 1'b0;
                    rsel         <= !rsel;
                end
            end
            if (u_acc) begin
                ch <= step_end ? '0 : ch + CHW'(1);
                if (step_end) ob <= u_end ? '0 : ob + OBW'(1);
                if (u_end) inU <= 1'b0;
            end
            zcw <= u_end ? '0 : zcw + CHW'(wez);
        end
    end

    // ---------------------------------------------------------------- e_z travels with the linear
    logic [OBW-1:0] yo;
    logic [OWW-1:0] ywl;
    logic           yend, ez_pop;
    assign yend   = yo == {ywl, LGG'(GL - 1)};
    assign ez_pop = m_valid && m_ready && yend;
    always_ff @(posedge clk)
        if (!rst_n) yo <= '0;
        else if (m_valid && m_ready) yo <= yend ? '0 : yo + OBW'(1);

    logic       ez_valid;
    logic [2:0] ez_cnt;
    sync_fifo #(.W(EW + OWW), .DEPTH(4)) u_ez (
        .clk, .rst_n,
        .s_valid(ez_push), .s_ready(ez_rdy), .s_data({q_cfg[TW +: OWW], q_ez}),
        .m_valid(ez_valid), .m_ready(ez_pop), .m_data({ywl, m_ez}), .count(ez_cnt)
    );

    logic [XWW-1:0] f_wxl;
    logic [OWW-1:0] f_wol;
    logic [TW-1:0]  f_rsl;
    assign {f_wxl, f_wol, f_rsl} = q_cfg;
    always_ff @(posedge clk) if (rst_n) begin
        if (ez_push && !ez_rdy) $error("lowrank_slice: e_z FIFO overflow");
        if (m_valid && !ez_valid) $error("lowrank_slice: y beat without an e_z");
        if (q_acc && (32'(f_wxl) >= NWX || 32'(f_wol) >= NWO || 32'(f_rsl) >= RS)) $error("lowrank_slice: shape outside the maxima");
        if (ez_push && 32'(qb) != (32'(f_wxl) + 1) * SPW - 1) $error("lowrank_slice: vector length and shape differ");
    end
    wire unused_ok = &{1'b0, ez_cnt};
endmodule
