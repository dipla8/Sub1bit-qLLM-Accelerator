// B1 axi_bridge: one DDR bank's ports of the core (NR read ports rq_*/rd_*, one write port wr_*; the ddr_model
// interface: word addresses, 512-bit words) onto one AXI4 master (Vitis m_axi, 512-bit data, 64-bit addresses).
//
// Reads: each port's request (base word address + length) is cut into INCR bursts of at most 64 beats that never
//   cross a 4 KB page (64 words); ARID = the port. A burst is issued only when the port's return FIFO has room
//   for all of its beats (credit reserved at issue), so RREADY is always 1 and R beats of different IDs may
//   interleave freely; within one ID the AXI order is the request order. Ports take turns burst by burst.
// Writes: single-beat bursts (AWLEN 0), AW and W in either order; at most MAXW writes without their B response.
//   wr_quiet = no write in flight: after it, every accepted write is visible to reads (AXI gives no ordering
//   between IDs, so the core waits for it before the next token may read the KV it just wrote).
// The word address is the byte address / 64: the host's buffer base (4 KB aligned in XRT) is added outside.
module axi_bridge #(
    parameter int NR   = 3,
    parameter int WAW  = 58,        // word address width (64-bit byte address)
    parameter int RFD  = 128,       // return FIFO depth per read port (power of two, >= 64)
    parameter int MAXW = 16
) (
    input  logic                  clk,
    input  logic                  rst_n,
    // core side
    input  logic [NR-1:0]         rq_valid,
    output logic [NR-1:0]         rq_ready,
    input  logic [NR*WAW-1:0]     rq_addr,
    input  logic [NR*16-1:0]      rq_len,
    output logic [NR-1:0]         rd_valid,
    input  logic [NR-1:0]         rd_ready,
    output logic [NR*512-1:0]     rd_data,
    output logic [NR-1:0]         rd_idle,          // no request, burst or word of the port left
    input  logic                  wr_valid,
    output logic                  wr_ready,
    input  logic [WAW-1:0]        wr_addr,
    input  logic [511:0]          wr_data,
    input  logic [63:0]           wr_strb,
    output logic                  wr_quiet,
    // AXI4 master
    output logic                  m_axi_arvalid,
    input  logic                  m_axi_arready,
    output logic [63:0]           m_axi_araddr,
    output logic [7:0]            m_axi_arlen,
    output logic [2:0]            m_axi_arsize,
    output logic [1:0]            m_axi_arburst,
    output logic [1:0]            m_axi_arid,
    input  logic                  m_axi_rvalid,
    output logic                  m_axi_rready,
    input  logic [511:0]          m_axi_rdata,
    input  logic [1:0]            m_axi_rid,
    input  logic                  m_axi_rlast,
    input  logic [1:0]            m_axi_rresp,
    output logic                  m_axi_awvalid,
    input  logic                  m_axi_awready,
    output logic [63:0]           m_axi_awaddr,
    output logic [7:0]            m_axi_awlen,
    output logic [2:0]            m_axi_awsize,
    output logic [1:0]            m_axi_awburst,
    output logic [1:0]            m_axi_awid,
    output logic                  m_axi_wvalid,
    input  logic                  m_axi_wready,
    output logic [511:0]          m_axi_wdata,
    output logic [63:0]           m_axi_wstrb,
    output logic                  m_axi_wlast,
    input  logic                  m_axi_bvalid,
    output logic                  m_axi_bready,
    input  logic [1:0]            m_axi_bresp,
    input  logic [1:0]            m_axi_bid
);
    localparam int PW = (NR > 1) ? $clog2(NR) : 1;
    localparam int CW = $clog2(RFD + 1);

    initial assert (NR <= 4 && RFD >= 64) else $error("axi_bridge: NR <= 4 (2-bit IDs), RFD >= 64");

    // ---------------------------------------------------------------- read: per-port cursor + return FIFO
    logic [NR-1:0]     cur_v, can, f_rdy;
    logic [WAW-1:0]    cur_a [NR];
    logic [15:0]       cur_n [NR];
    // Two registered steps per burst, so that a port issues at most every third cycle (its bursts have up to 64 beats):
    // 1 the burst length and whether it ends the request, 2 whether the return FIFO has room (it can only gain room
    // until the port issues). A burst that doesn't end the request ends on a 64-word boundary: the next one starts at
    // the next multiple of 64, whatever the length was.
    logic [6:0]        blen  [NR];
    logic [NR-1:0]     blv, bend, iss;
    logic [CW-1:0]     resv  [NR];            // FIFO words + beats in flight
    logic [PW-1:0]     rr, pick;
    logic              any, ar_v;

    for (genvar p = 0; p < NR; p++) begin : rp
        logic [CW-1:0] fc;
        assign rq_ready[p] = !cur_v[p];
        logic [6:0] bl;
        assign bl          = (32'(cur_n[p]) < 64 - 32'(cur_a[p][5:0])) ? 7'(cur_n[p]) : 7'(64 - 32'(cur_a[p][5:0]));
        assign iss[p]      = (!ar_v || m_axi_arready) && any && 32'(pick) == p;
        always_ff @(posedge clk) begin
            blen[p] <= bl;
            bend[p] <= 16'(bl) == cur_n[p];
            blv[p]  <= rst_n && cur_v[p] && !iss[p];
            can[p]  <= rst_n && blv[p] && !iss[p] && 32'(resv[p]) + 32'(blen[p]) <= RFD;
        end
        assign rd_idle[p]  = !cur_v[p] && resv[p] == '0;
        sync_fifo #(.W(512), .DEPTH(RFD)) u_ret (
            .clk, .rst_n, .s_valid(m_axi_rvalid && 32'(m_axi_rid) == p), .s_ready(f_rdy[p]), .s_data(m_axi_rdata),
            .m_valid(rd_valid[p]), .m_ready(rd_ready[p]), .m_data(rd_data[p*512 +: 512]), .count(fc)
        );
        wire unused_fc = &{1'b0, fc};
    end

    always_comb begin
        any  = 1'b0;
        pick = rr;
        for (int k = NR - 1; k >= 0; k--)
            if (can[PW'((32'(rr) + k) % NR)]) begin
                any  = 1'b1;
                pick = PW'((32'(rr) + k) % NR);
            end
    end

    logic [PW-1:0] ar_p;
    logic [WAW-1:0] ar_a;
    logic [6:0]    ar_n;
    assign m_axi_arvalid = ar_v;
    assign m_axi_araddr  = {ar_a, 6'd0};
    assign m_axi_arlen   = 8'(ar_n - 7'd1);
    assign m_axi_arsize  = 3'd6;
    assign m_axi_arburst = 2'd1;
    assign m_axi_arid    = 2'(ar_p);
    assign m_axi_rready  = 1'b1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cur_v <= '0;
            ar_v  <= 1'b0;
            rr    <= '0;
            for (int p = 0; p < NR; p++) resv[p] <= '0;
        end else begin
            for (int p = 0; p < NR; p++) begin
                if (rq_valid[p] && rq_ready[p]) begin
                    cur_v[p] <= rq_len[p*16 +: 16] != '0;
                    cur_a[p] <= rq_addr[p*WAW +: WAW];
                    cur_n[p] <= rq_len[p*16 +: 16];
                end
                if (iss[p]) begin
                    cur_a[p] <= {cur_a[p][WAW-1:6] + (WAW-6)'(1), 6'd0};
                    cur_n[p] <= cur_n[p] - 16'(blen[p]);
                    if (bend[p]) cur_v[p] <= 1'b0;
                end
                resv[p] <= resv[p] + (iss[p] ? CW'(blen[p]) : CW'(0))
                                   - CW'(rd_valid[p] && rd_ready[p]);
            end
            if (m_axi_arready) ar_v <= 1'b0;
            if ((!ar_v || m_axi_arready) && any) begin
                ar_v        <= 1'b1;
                ar_p        <= pick;
                ar_a        <= cur_a[pick];
                ar_n        <= blen[pick];
                rr          <= PW'((32'(pick) + 1) % NR);
            end
        end
    end

    // ---------------------------------------------------------------- write: single beats, B counted
    logic                    aw_ok, w_ok;
    localparam int WCW = $clog2(MAXW + 1);
    logic [WCW-1:0]          wout;
    logic                    room, aw_hs, w_hs, done_w;
    assign room          = 32'(wout) < MAXW;
    assign m_axi_awvalid = wr_valid && room && !aw_ok;
    assign m_axi_wvalid  = wr_valid && room && !w_ok;
    assign m_axi_awaddr  = {wr_addr, 6'd0};
    assign m_axi_awlen   = 8'd0;
    assign m_axi_awsize  = 3'd6;
    assign m_axi_awburst = 2'd1;
    assign m_axi_awid    = 2'd0;
    assign m_axi_wdata   = wr_data;
    assign m_axi_wstrb   = wr_strb;
    assign m_axi_wlast   = 1'b1;
    assign m_axi_bready  = 1'b1;
    assign aw_hs         = m_axi_awvalid && m_axi_awready;
    assign w_hs          = m_axi_wvalid && m_axi_wready;
    assign done_w        = wr_valid && room && (aw_ok || aw_hs) && (w_ok || w_hs);
    assign wr_ready      = done_w;
    assign wr_quiet      = wout == '0 && !wr_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            aw_ok <= 1'b0;
            w_ok  <= 1'b0;
            wout  <= '0;
        end else begin
            aw_ok <= done_w ? 1'b0 : (aw_ok || aw_hs);
            w_ok  <= done_w ? 1'b0 : (w_ok || w_hs);
            wout  <= wout + WCW'(done_w) - WCW'(m_axi_bvalid);
        end
    end

    always_ff @(posedge clk) begin
        if (m_axi_rvalid && (32'(m_axi_rid) >= NR || !f_rdy[m_axi_rid[PW-1:0]])) $error("axi_bridge: R beat without room");
        if (m_axi_rvalid && m_axi_rresp != 2'd0) $error("axi_bridge: read error response");
        if (m_axi_bvalid && m_axi_bresp != 2'd0) $error("axi_bridge: write error response");
        if (m_axi_bvalid && wout == '0) $error("axi_bridge: B without a write");
    end
    wire unused_ok = &{1'b0, m_axi_rlast, m_axi_bid};
endmodule
