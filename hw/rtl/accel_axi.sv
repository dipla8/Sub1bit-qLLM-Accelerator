// B1 accel_axi: accel_core behind the Vitis RTL-kernel interfaces: one AXI4-Lite control slave (ctrl_regs,
// ap_ctrl_hs) and 4 AXI4 masters, one per DDR bank (axi_bridge). AXI signals of the 4 masters are packed vectors
// here (bank b at [b * width +: width]); board/u250/accel_u250.sv gives them the m0b_axi_* names Vitis wants.
//
// Banks: bank b holds slice b's weight blob, its KV cache and its aux region (golden/images.py, accel_golden.py),
// at word addresses relative to the bankb buffer address. Bank 0 also serves the io buffer (read port 3, and its
// write port shared with the KV writes through a locked arbiter). io buffer, in 512-bit words from the io address:
//   [0, NPW)                    the parameter memories, regions 0-3 back to back (pw_addr order; read only when
//                               flags[0]): s_pre NL*576, s_post NL*640, norms NL*128 + 64, q/k norms NL*8
//                               flags[0] also reloads the on-chip weight words from the blobs (weight_streamer), so
//                               it must be set in the first run and whenever the weights change
//   [NPW, NPW + PMAX/16)        prompt ids, 32 bits each, 16 per word (id i at word NPW + i/16, bits 32*(i%16))
//   NPW + PMAX/16               written at the end: the number of generated ids
//   [NPW + PMAX/16 + 1, ...)    the generated ids, 16 per word (written as they come, byte-strobed)
// Run: ap_start -> [load parameters] -> core start(plen, max_new, eos) -> prompt in -> ids out -> count word ->
// all writes acknowledged -> ap_done. KV of a previous run is not reused (each run starts at position 0).
// The weight streamers are reset while the kernel is idle and released after a flush (K_FLUSH: no weight burst of
// the last run left in any bridge), so no DDR read happens before the host has set the bank addresses and every
// run streams from layer 0 word 0.
module accel_axi #(
    parameter int NL        = 28,
    parameter int NV        = 1024,
    parameter int K         = 64,
    parameter int PMAX      = 2048,
    parameter int AW        = 26,
    parameter int WPL       = 24224,
    parameter int KVBASE    = 0,
    parameter int AUXBASE   = 0,
    parameter int OCN       = 7
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              s_axi_awvalid,
    output logic              s_axi_awready,
    input  logic [11:0]       s_axi_awaddr,
    input  logic              s_axi_wvalid,
    output logic              s_axi_wready,
    input  logic [31:0]       s_axi_wdata,
    input  logic [3:0]        s_axi_wstrb,
    output logic              s_axi_bvalid,
    input  logic              s_axi_bready,
    output logic [1:0]        s_axi_bresp,
    input  logic              s_axi_arvalid,
    output logic              s_axi_arready,
    input  logic [11:0]       s_axi_araddr,
    output logic              s_axi_rvalid,
    input  logic              s_axi_rready,
    output logic [31:0]       s_axi_rdata,
    output logic [1:0]        s_axi_rresp,
    /* verilator lint_off SYMRSVDWORD */
    output logic              interrupt,
    /* verilator lint_on SYMRSVDWORD */
    output logic [3:0]        m_axi_arvalid,
    input  logic [3:0]        m_axi_arready,
    output logic [4*64-1:0]   m_axi_araddr,
    output logic [4*8-1:0]    m_axi_arlen,
    output logic [4*3-1:0]    m_axi_arsize,
    output logic [4*2-1:0]    m_axi_arburst,
    output logic [4*2-1:0]    m_axi_arid,
    input  logic [3:0]        m_axi_rvalid,
    output logic [3:0]        m_axi_rready,
    input  logic [4*512-1:0]  m_axi_rdata,
    input  logic [4*2-1:0]    m_axi_rid,
    input  logic [3:0]        m_axi_rlast,
    input  logic [4*2-1:0]    m_axi_rresp,
    output logic [3:0]        m_axi_awvalid,
    input  logic [3:0]        m_axi_awready,
    output logic [4*64-1:0]   m_axi_awaddr,
    output logic [4*8-1:0]    m_axi_awlen,
    output logic [4*3-1:0]    m_axi_awsize,
    output logic [4*2-1:0]    m_axi_awburst,
    output logic [4*2-1:0]    m_axi_awid,
    output logic [3:0]        m_axi_wvalid,
    input  logic [3:0]        m_axi_wready,
    output logic [4*512-1:0]  m_axi_wdata,
    output logic [4*64-1:0]   m_axi_wstrb,
    output logic [3:0]        m_axi_wlast,
    input  logic [3:0]        m_axi_bvalid,
    output logic [3:0]        m_axi_bready,
    input  logic [4*2-1:0]    m_axi_bresp,
    input  logic [4*2-1:0]    m_axi_bid
);
    localparam int WAW = 58;
    localparam int R0  = NL * 576, R1 = NL * 640, R2 = NL * 128 + 64, R3 = NL * 8;
    localparam int NPW = R0 + R1 + R2 + R3;
    localparam int PO  = NPW, OO = NPW + PMAX / 16;

    initial assert (NPW < 65536 && PMAX % 16 == 0) else $error("accel_axi: parameter image too large");

    // ---------------------------------------------------------------- control registers
    logic        ap_start, ap_done, ap_idle;
    logic [31:0] plen, max_new, eos, flags;
    logic [63:0] bank [4];
    logic [63:0] io;
    ctrl_regs u_regs (
        .clk, .rst_n, .s_axi_awvalid, .s_axi_awready, .s_axi_awaddr, .s_axi_wvalid, .s_axi_wready, .s_axi_wdata,
        .s_axi_wstrb, .s_axi_bvalid, .s_axi_bready, .s_axi_bresp, .s_axi_arvalid, .s_axi_arready, .s_axi_araddr,
        .s_axi_rvalid, .s_axi_rready, .s_axi_rdata, .s_axi_rresp, .interrupt, .ap_start, .ap_done, .ap_idle,
        .plen, .max_new, .eos, .flags, .bank0(bank[0]), .bank1(bank[1]), .bank2(bank[2]), .bank3(bank[3]), .io
    );
    logic [WAW-1:0] io_w;
    assign io_w = io[63:6];

    // ---------------------------------------------------------------- core
    logic             c_start, c_busy, p_valid, p_ready, o_valid, o_ready, o_last, pw_valid, wr_quiet, ws_run;
    logic [3:0]       w_idle;
    logic [17:0]      p_id, o_id, pw_addr;
    logic [511:0]     pw_data;
    logic [11:0]      rq_v, rq_r, rd_v, rd_r;
    logic [12*AW-1:0] rq_a;
    logic [12*16-1:0] rq_l;
    logic [12*512-1:0] rd_d;
    logic [3:0]       wr_v, wr_r, quiet;
    logic [4*AW-1:0]  wr_a;
    logic [4*512-1:0] wr_d;
    logic [4*64-1:0]  wr_s;
    assign wr_quiet = &quiet;

    accel_core #(.NL(NL), .LW(5), .NV(NV), .K(K), .IDW(18), .PW(16), .NGW(16), .PMAX(PMAX), .AW(AW), .WPL(WPL),
                 .KVBASE(KVBASE), .AUXBASE(AUXBASE), .OCN(OCN)) u_core (
        .clk, .rst_n, .start(c_start), .plen(plen[15:0]), .max_new(max_new[15:0]), .eos(eos[17:0]), .busy(c_busy),
        .p_valid, .p_ready, .p_id, .o_valid, .o_ready, .o_id, .o_last, .pw_valid, .pw_addr, .pw_data, .wr_quiet,
        .ws_run, .ws_load(flags[0]),
        .rq_valid(rq_v), .rq_ready(rq_r), .rq_addr(rq_a), .rq_len(rq_l), .rd_valid(rd_v), .rd_ready(rd_r),
        .rd_data(rd_d), .wr_valid(wr_v), .wr_ready(wr_r), .wr_addr(wr_a), .wr_data(wr_d), .wr_strb(wr_s)
    );

    // ---------------------------------------------------------------- io unit (bank 0, read port 3)
    typedef enum logic [3:0] {K_IDLE, K_FLUSH, K_PRQ, K_PDAT, K_GO, K_QRQ, K_RUN, K_CNT, K_FIN, K_DONE} kst_t;
    kst_t         kst;
    logic         io_rqv, io_rqr, io_rdv, io_rdr;
    logic [WAW-1:0] io_rqa;
    logic [15:0]  io_rql;
    logic [511:0] io_rdd;
    logic [1:0]   preg;
    logic [15:0]  poff, pcnt, pi, on;
    logic [3:0]   lane;
    logic         ow_v, ow_r, last_seen;
    logic [WAW-1:0] ow_a;
    logic [511:0] ow_d;
    logic [63:0]  ow_s;

    assign ap_idle  = kst == K_IDLE;
    assign ws_run   = kst != K_IDLE && kst != K_FLUSH && kst != K_DONE;
    assign io_rqv   = kst == K_PRQ || kst == K_QRQ;
    assign io_rqa   = io_w + ((kst == K_PRQ) ? WAW'(0) : WAW'(PO));
    assign io_rql   = (kst == K_PRQ) ? 16'(NPW) : 16'((32'(plen[15:0]) + 15) >> 4);
    assign pw_valid = kst == K_PDAT && io_rdv;
    assign pw_addr  = {preg, poff};
    assign pw_data  = io_rdd;
    assign c_start  = kst == K_GO;
    assign p_valid  = kst == K_RUN && io_rdv && pi != plen[15:0];
    assign p_id     = io_rdd[32 * 32'(lane) +: 18];
    assign io_rdr   = (kst == K_PDAT) || (p_valid && p_ready && (lane == 4'd15 || pi == plen[15:0] - 16'd1));
    assign o_ready  = kst == K_RUN && !ow_v;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            kst     <= K_IDLE;
            ow_v    <= 1'b0;
            ap_done <= 1'b0;
        end else begin
            ap_done <= 1'b0;
            if (ow_v && ow_r) ow_v <= 1'b0;
            case (kst)
                K_IDLE: if (ap_start) begin
                    preg <= '0;
                    poff <= '0;
                    pcnt <= '0;
                    kst  <= K_FLUSH;
                end
                // the previous run's weight bursts still in the bridges drain into the (reset) streamers first
                K_FLUSH: if (&w_idle) kst <= flags[0] ? K_PRQ : K_GO;
                K_PRQ: if (io_rqr) kst <= K_PDAT;
                K_PDAT: if (io_rdv) begin
                    pcnt <= pcnt + 16'd1;
                    if (32'(poff) == ((preg == 2'd0) ? R0 : (preg == 2'd1) ? R1 : (preg == 2'd2) ? R2 : R3) - 1) begin
                        preg <= preg + 2'd1;
                        poff <= '0;
                    end else begin
                        poff <= poff + 16'd1;
                    end
                    if (32'(pcnt) == NPW - 1) kst <= K_GO;
                end
                K_GO: begin
                    pi        <= '0;
                    lane      <= '0;
                    on        <= '0;
                    last_seen <= 1'b0;
                    kst       <= K_QRQ;
                end
                K_QRQ: if (io_rqr) kst <= K_RUN;
                K_RUN: begin
                    if (p_valid && p_ready) begin
                        pi   <= pi + 16'd1;
                        lane <= lane + 4'd1;
                    end
                    if (o_valid && o_ready) begin
                        ow_v      <= 1'b1;
                        ow_a      <= io_w + WAW'(OO) + WAW'(on[15:4]) + WAW'(1);
                        ow_d      <= 512'(o_id) << (32 * 32'(on[3:0]));
                        ow_s      <= 64'hF << (4 * 32'(on[3:0]));
                        on        <= on + 16'd1;
                        last_seen <= o_last;
                    end
                    if (last_seen && !ow_v) kst <= K_CNT;
                end
                K_CNT: begin
                    ow_v <= 1'b1;
                    ow_a <= io_w + WAW'(OO);
                    ow_d <= 512'(on);
                    ow_s <= 64'hF;
                    kst  <= K_FIN;
                end
                K_FIN: if (!ow_v && wr_quiet && !c_busy) begin
                    ap_done <= 1'b1;
                    kst     <= K_DONE;
                end
                K_DONE: kst <= K_IDLE;         // ap_start is low again (cleared by ap_done)
                default: kst <= K_IDLE;
            endcase
        end
    end

    // ---------------------------------------------------------------- bank 0 write arbiter (KV vs io), locked
    logic         w0_v, w0_r, wlock, wcur, wsel;
    logic [WAW-1:0] w0_a;
    logic [511:0] w0_d;
    logic [63:0]  w0_s;
    assign wsel  = wlock ? wcur : !wr_v[0] && ow_v;
    assign w0_v  = wsel ? ow_v : wr_v[0];
    assign w0_a  = wsel ? ow_a : bank[0][63:6] + WAW'(wr_a[0 +: AW]);
    assign w0_d  = wsel ? ow_d : wr_d[0 +: 512];
    assign w0_s  = wsel ? ow_s : wr_s[0 +: 64];
    assign ow_r  = wsel && w0_r;
    assign wr_r[0] = !wsel && w0_r;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wlock <= 1'b0;
        end else begin
            wlock <= w0_v && !w0_r;
            wcur  <= wsel;
        end
    end

    // ---------------------------------------------------------------- 4 bridges
    for (genvar b = 0; b < 4; b++) begin : br
        localparam int NR = (b == 0) ? 4 : 3;
        logic [NR-1:0]     q_v, q_r, d_v, d_r;
        logic [NR*WAW-1:0] q_a;
        logic [NR*16-1:0]  q_l;
        logic [NR*512-1:0] d_d;
        logic [NR-1:0]     r_idle;
        assign w_idle[b] = r_idle[0];
        wire unused_ri = &{1'b0, r_idle[NR-1:1]};
        logic              bw_v, bw_r;
        logic [WAW-1:0]    bw_a;
        logic [511:0]      bw_d;
        logic [63:0]       bw_s;
        for (genvar p = 0; p < 3; p++) begin : cp
            assign q_v[p]                = rq_v[3 * b + p];
            assign rq_r[3 * b + p]       = q_r[p];
            assign q_a[p * WAW +: WAW]   = bank[b][63:6] + WAW'(rq_a[(3 * b + p) * AW +: AW]);
            assign q_l[p * 16 +: 16]     = rq_l[(3 * b + p) * 16 +: 16];
            assign rd_v[3 * b + p]       = d_v[p];
            assign d_r[p]                = rd_r[3 * b + p];
            assign rd_d[(3 * b + p) * 512 +: 512] = d_d[p * 512 +: 512];
        end
        if (b == 0) begin : io_port
            assign q_v[3]               = io_rqv;
            assign io_rqr               = q_r[3];
            assign q_a[3 * WAW +: WAW]  = io_rqa;
            assign q_l[3 * 16 +: 16]    = io_rql;
            assign io_rdv               = d_v[3];
            assign d_r[3]               = io_rdr;
            assign io_rdd               = d_d[3 * 512 +: 512];
            assign bw_v = w0_v;
            assign w0_r = bw_r;
            assign bw_a = w0_a;
            assign bw_d = w0_d;
            assign bw_s = w0_s;
        end else begin : kv_port
            assign bw_v    = wr_v[b];
            assign wr_r[b] = bw_r;
            assign bw_a    = bank[b][63:6] + WAW'(wr_a[b * AW +: AW]);
            assign bw_d    = wr_d[b * 512 +: 512];
            assign bw_s    = wr_s[b * 64 +: 64];
        end
        axi_bridge #(.NR(NR), .WAW(WAW), .RFD(128), .MAXW(16)) u_br (
            .clk, .rst_n, .rq_valid(q_v), .rq_ready(q_r), .rq_addr(q_a), .rq_len(q_l),
            .rd_valid(d_v), .rd_ready(d_r), .rd_data(d_d), .rd_idle(r_idle),
            .wr_valid(bw_v), .wr_ready(bw_r), .wr_addr(bw_a), .wr_data(bw_d), .wr_strb(bw_s), .wr_quiet(quiet[b]),
            .m_axi_arvalid(m_axi_arvalid[b]), .m_axi_arready(m_axi_arready[b]), .m_axi_araddr(m_axi_araddr[b*64 +: 64]),
            .m_axi_arlen(m_axi_arlen[b*8 +: 8]), .m_axi_arsize(m_axi_arsize[b*3 +: 3]),
            .m_axi_arburst(m_axi_arburst[b*2 +: 2]), .m_axi_arid(m_axi_arid[b*2 +: 2]),
            .m_axi_rvalid(m_axi_rvalid[b]), .m_axi_rready(m_axi_rready[b]), .m_axi_rdata(m_axi_rdata[b*512 +: 512]),
            .m_axi_rid(m_axi_rid[b*2 +: 2]), .m_axi_rlast(m_axi_rlast[b]), .m_axi_rresp(m_axi_rresp[b*2 +: 2]),
            .m_axi_awvalid(m_axi_awvalid[b]), .m_axi_awready(m_axi_awready[b]),
            .m_axi_awaddr(m_axi_awaddr[b*64 +: 64]), .m_axi_awlen(m_axi_awlen[b*8 +: 8]),
            .m_axi_awsize(m_axi_awsize[b*3 +: 3]), .m_axi_awburst(m_axi_awburst[b*2 +: 2]),
            .m_axi_awid(m_axi_awid[b*2 +: 2]), .m_axi_wvalid(m_axi_wvalid[b]), .m_axi_wready(m_axi_wready[b]),
            .m_axi_wdata(m_axi_wdata[b*512 +: 512]), .m_axi_wstrb(m_axi_wstrb[b*64 +: 64]),
            .m_axi_wlast(m_axi_wlast[b]), .m_axi_bvalid(m_axi_bvalid[b]), .m_axi_bready(m_axi_bready[b]),
            .m_axi_bresp(m_axi_bresp[b*2 +: 2]), .m_axi_bid(m_axi_bid[b*2 +: 2])
        );
    end
    wire unused_ok = &{1'b0, plen[31:16], max_new[31:16], eos[31:18], flags[31:1], io[5:0], bank[0][5:0],
                       bank[1][5:0], bank[2][5:0], bank[3][5:0]};
endmodule
