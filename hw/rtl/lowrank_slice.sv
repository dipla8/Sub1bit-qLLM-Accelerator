// U4 lowrank_slice: FINAL PLAN stages a-d fused for one slice (one DDR channel's rank range). No barrier anywhere:
// the stream of weight records drives everything, and each z_k goes from GEMV#1 to GEMV#2 through a small FIFO.
//
//   x_* : the input vector, PL bf16 elements of x and of s_pre per beat (IN/PL beats)  -> U3a in_quant -> x buffer
//   w_* : the weight record stream of hw/golden/packer.py (512-bit words, record t = [V row t if t < RS] ++
//         [U column t-D if t >= D]). V words go to U1 sign_addtree with the matching x buffer word; U words go to
//         U2 sign_accum with z from U1's FIFO. Lookahead D = 6 records means z_k is waiting when u_k arrives (no stall for OUT >= 1024);
//         if it isn't, the stream simply waits (no data is lost or reordered).
//   m_* : OUT/LANES words of y (LANES lanes of ACCW-bit partial sums) and the linear's e_z: the cross-slice sum
//         and stage e (out_conv) come after this unit. lowrank_linear wraps it with out_conv for one slice.
//
// Overlap: the x buffer is a ping-pong pair. While one half feeds the current linear's V rows, stage a fills the
// other half with the next vector, so back-to-back linears stream with no gap (measured 0 cycles; a single buffer
// left a 50-164 cycle hole per linear). A half is released when the last V row of its linear has been read.
// e_z values travel in a 4-deep FIFO alongside.
// Shapes: IN, OUT, RS are the maxima (buffer sizes). Each x vector carries its linear's shape, held on all its
// beats: x_wxl = IN/LANES - 1, x_wol = OUT/LANES - 1, x_rsl = RS - 1 (this slice's rank count), so one slice runs
// all seven linears of a layer back to back. The shape travels with the x half (ping-pong) and is latched when the
// linear's first record starts; OUT words leave with their e_z. Requires RS >= D and IN, OUT multiples of LANES.
// Latency / II: see hw/PROGRESS.md (measured by tb/lowrank_linear). Weight stream: 1 word per cycle sustained.
module lowrank_slice #(
    parameter int IN    = 2048,
    parameter int OUT   = 1024,
    parameter int RS    = 640,
    parameter int D     = 6,
    parameter int LANES = 512,
    parameter int XW    = 16,
    parameter int GROUP = 0,          // stage-a exponent group (golden Fmt.group): 0 = whole vector (F16), 32 (F8X)
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int ZW    = 30,
    parameter int ACCW  = 40,
    parameter int PL    = 32,
    parameter int EW    = 12
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    x_valid,
    output logic                    x_ready,
    input  logic [PL*16-1:0]        x_x,
    input  logic [PL*16-1:0]        x_sp,
    input  logic [(IN/LANES > 1 ? $clog2(IN/LANES) : 1)-1:0]   x_wxl,
    input  logic [(OUT/LANES > 1 ? $clog2(OUT/LANES) : 1)-1:0] x_wol,
    input  logic [$clog2(RS + D + 1)-1:0] x_rsl,
    input  logic                    w_valid,
    output logic                    w_ready,
    input  logic [LANES-1:0]        w_data,
    output logic                    m_valid,
    input  logic                    m_ready,
    output logic [LANES*ACCW-1:0]   m_y,
    output logic signed [EW-1:0]    m_ez
);
    localparam int GT   = (GROUP == 0) ? LANES : GROUP;   // U1 shift group
    localparam int NG   = LANES / GT;
    localparam int NWX  = IN / LANES;                      // words per V row
    localparam int NWO  = OUT / LANES;                     // words per U column
    localparam int SPW  = LANES / PL;                      // stage-a beats per x word
    localparam int NB   = IN / PL;
    localparam int BPGT = GT / PL;                         // stage-a beats per U1 group
    localparam int TW   = $clog2(RS + D + 1);
    localparam int XWW  = (NWX > 1) ? $clog2(NWX) : 1;
    localparam int OWW  = (NWO > 1) ? $clog2(NWO) : 1;
    localparam int BW   = $clog2(NB + 1);
    localparam int IWB  = $clog2(2 * NB);
    localparam int XBW  = $clog2(2 * NWX);
    localparam int CFW  = XWW + OWW + TW;                  // shape: {wxl, wol, rsl}

    initial begin
        assert (RS >= D) else $error("lowrank_slice: RS must be >= D");
        assert (IN % LANES == 0 && OUT % LANES == 0) else $error("lowrank_slice: IN, OUT must be multiples of LANES");
        assert (GT % PL == 0) else $error("lowrank_slice: the U1 group must be a multiple of PL");
    end

    // ---------------------------------------------------------------- stage a -> x buffer
    logic                 qa_valid, qa_ready, qa_last;
    logic [PL*XW-1:0]     qa_q;
    logic [SHW-1:0]       qa_sh;
    logic signed [EW-1:0] qa_ez;

    logic [BW-1:0]  xb, xnb;            // x beat counter, beats in this vector
    logic           cf_push, cf_rdy, cf_v;
    logic [CFW-1:0] cf_head;
    logic [2:0]     cf_cnt;
    assign xnb     = BW'((32'(x_wxl) + 1) * SPW);
    assign cf_push = x_valid && x_ready && xb == '0;
    always_ff @(posedge clk)
        if (!rst_n) xb <= '0;
        else if (x_valid && x_ready) xb <= (xb == xnb - BW'(1)) ? '0 : xb + BW'(1);

    sync_fifo #(.W(CFW), .DEPTH(4)) u_cfg (
        .clk, .rst_n, .s_valid(cf_push), .s_ready(cf_rdy), .s_data({x_wxl, x_wol, x_rsl}),
        .m_valid(cf_v), .m_ready(qa_valid && qa_ready && qa_last), .m_data(cf_head), .count(cf_cnt)
    );

    in_quant #(.IN(IN), .PL(PL), .XW(XW), .GROUP(GROUP), .DZ(DZ), .SHW(SHW), .EW(EW)) u_a (
        .clk, .rst_n,
        .s_valid(x_valid), .s_ready(x_ready), .s_x(x_x), .s_sp(x_sp), .s_nb(16'(xnb)),
        .m_valid(qa_valid), .m_ready(qa_ready), .m_q(qa_q), .m_sh(qa_sh), .m_ez(qa_ez), .m_last(qa_last)
    );

    logic [1:0]       loaded;          // per half: holds a complete quantized vector
    logic             wsel, rsel;      // half being written by stage a / read by the V rows
    logic             xloaded;
    logic [BW-1:0]    qb;
    logic [SHW-1:0]   xsh  [2*NB];
    logic [CFW-1:0]   hcfg [2];        // shape of the vector in each half
    logic             ez_push, ez_rdy;
    assign qa_ready = !loaded[wsel];
    assign xloaded  = loaded[rsel];
    assign ez_push  = qa_valid && qa_ready && qa_last;

    always_ff @(posedge clk)
        if (qa_valid && qa_ready) begin
            xsh[IWB'(32'(wsel) * NB + 32'(qb))]  <= qa_sh;
            if (qa_last) hcfg[wsel] <= cf_head;
        end

    // ---------------------------------------------------------------- record parser
    logic [TW-1:0]  t;
    logic           inU;
    logic [XWW-1:0] wv;
    logic [OWW-1:0] wu;

    // the current linear's shape: taken from its x half when its first record starts, then held to its last record
    logic           lstart;
    logic [CFW-1:0] cur_cfg, cfg;
    logic [XWW-1:0] c_wxl;
    logic [OWW-1:0] c_wol;
    logic [TW-1:0]  c_rsl;
    assign lstart = t == '0 && wv == '0 && !inU;
    assign cfg    = lstart ? hcfg[rsel] : cur_cfg;
    assign {c_wxl, c_wol, c_rsl} = cfg;

    logic a_valid, a_ready, u_valid, u_ready, zf_valid, zf_ready;
    logic signed [ZW-1:0] zf_z;
    logic [LANES*XW-1:0]  a_x;
    logic [NG*SHW-1:0]    a_sh;

    assign a_valid = w_valid && !inU && xloaded;
    assign u_valid = w_valid && inU && zf_valid;
    assign w_ready = inU ? (u_ready && zf_valid) : (a_ready && xloaded);
    assign zf_ready = u_valid && u_ready && (wu == c_wol);

    for (genvar s = 0; s < SPW; s++) begin : xw
        // bank s holds beats s, s + SPW, ...: one write and one read port each (distributed RAM)
        logic [PL*XW-1:0] xseg [2*NWX];
        always_ff @(posedge clk)
            if (qa_valid && qa_ready && 32'(qb) % SPW == s) xseg[XBW'(32'(wsel) * NWX + 32'(qb) / SPW)] <= qa_q;
        assign a_x[s*PL*XW +: PL*XW] = xseg[XBW'(32'(rsel) * NWX + 32'(wv))];
    end
    for (genvar g = 0; g < NG; g++) begin : xg
        assign a_sh[g*SHW +: SHW] = xsh[IWB'(32'(rsel) * NB + 32'(wv) * SPW + g * BPGT)];
    end

    sign_addtree #(.LANES(LANES), .XW(XW), .GROUP(GT), .DZ(DZ), .SHW(SHW), .ZW(ZW)) u_b (
        .clk, .rst_n,
        .s_valid(a_valid), .s_ready(a_ready), .s_sign(w_data), .s_x(a_x), .s_sh(a_sh),
        .s_last(wv == c_wxl),
        .m_valid(zf_valid), .m_ready(zf_ready), .m_z(zf_z)
    );

    sign_accum #(.LANES(LANES), .ZW(ZW), .ACCW(ACCW), .NW(NWO)) u_d (
        .clk, .rst_n,
        .s_valid(u_valid), .s_ready(u_ready), .s_sign(w_data), .s_z(zf_z),
        .s_first(t == TW'(D)), .s_last(t == c_rsl + TW'(D)), .s_wlast(c_wol),
        .m_valid, .m_ready, .m_y
    );

    logic v_acc, u_acc;
    assign v_acc = a_valid && a_ready;
    assign u_acc = u_valid && u_ready;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            t       <= '0;
            inU     <= 1'b0;
            wv      <= '0;
            wu      <= '0;
            loaded  <= '0;
            wsel    <= 1'b0;
            rsel    <= 1'b0;
            qb      <= '0;
        end else begin
            if (qa_valid && qa_ready) begin
                qb <= qa_last ? '0 : qb + BW'(1);
                if (qa_last) begin
                    loaded[wsel] <= 1'b1;
                    wsel         <= !wsel;
                end
            end
            if (v_acc) begin
                if (lstart) cur_cfg <= hcfg[rsel];
                if (wv == c_wxl) begin
                    wv <= '0;
                    if (t == c_rsl) begin                         // last V row read: release this half
                        loaded[rsel] <= 1'b0;
                        rsel         <= !rsel;
                    end
                    if (t >= TW'(D)) inU <= 1'b1;                 // this record also has a U column
                    else begin
                        t   <= t + TW'(1);
                        inU <= !(t < c_rsl);
                    end
                end else begin
                    wv <= wv + XWW'(1);
                end
            end
            if (u_acc) begin
                if (wu == c_wol) begin
                    wu <= '0;
                    if (t == c_rsl + TW'(D)) begin
                        t   <= '0;
                        inU <= 1'b0;
                    end else begin
                        t   <= t + TW'(1);
                        inU <= !(t < c_rsl);
                    end
                end else begin
                    wu <= wu + OWW'(1);
                end
            end
        end
    end

    // ---------------------------------------------------------------- e_z travels with the linear
    logic [OWW-1:0] yo, ywl;
    logic           ez_pop;
    assign ez_pop = m_valid && m_ready && (yo == ywl);
    always_ff @(posedge clk)
        if (!rst_n) yo <= '0;
        else if (m_valid && m_ready) yo <= (yo == ywl) ? '0 : yo + OWW'(1);

    logic       ez_valid;
    logic [2:0] ez_cnt;
    logic [XWW-1:0] unused_wxl;
    logic [TW-1:0]  unused_rsl;
    assign {unused_wxl, unused_rsl} = {cf_head[CFW-1 -: XWW], cf_head[TW-1:0]};
    sync_fifo #(.W(EW + OWW), .DEPTH(4)) u_ez (
        .clk, .rst_n,
        .s_valid(ez_push), .s_ready(ez_rdy), .s_data({cf_head[TW +: OWW], qa_ez}),
        .m_valid(ez_valid), .m_ready(ez_pop), .m_data({ywl, m_ez}), .count(ez_cnt)
    );

    always_ff @(posedge clk) begin
        if (ez_push && !ez_rdy) $error("lowrank_slice: e_z FIFO overflow");
        if (m_valid && !ez_valid) $error("lowrank_slice: y word without an e_z");
        if (cf_push && !cf_rdy) $error("lowrank_slice: shape FIFO overflow");
        if (ez_push && !cf_v) $error("lowrank_slice: x vector without its shape");
        if (cf_push && (32'(x_wxl) >= NWX || 32'(x_wol) >= NWO || 32'(x_rsl) >= RS || 32'(x_rsl) + 1 < D))
            $error("lowrank_slice: shape outside the maxima");
    end
    wire unused_ok = &{1'b0, ez_cnt, cf_cnt, unused_wxl, unused_rsl};
endmodule
