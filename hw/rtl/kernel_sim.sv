// B1 kernel_sim: SIMULATION top for the board layer: accel_axi (the RTL kernel: AXI4-Lite control + 4 AXI4
// masters) on 4 axi_mem_model banks whose windows start at the 64-bit byte addresses (b + 1) << 32 (so the high
// halves of the address registers are used). The testbench drives s_axi_* like the host's XRT calls and reads the
// io buffer back through bank 0's peek port. Statistics per bank: R beats, writes applied, deepest read queue.
module kernel_sim #(
    parameter int NL      = 2,
    parameter int NV      = 1024,
    parameter int K       = 64,
    parameter int PMAX    = 64,
    parameter int AW      = 18,
    parameter int WPL     = 24224,
    parameter int KVBASE  = 49152,
    parameter int AUXBASE = 65536,
    parameter int BWN     = 1000,
    parameter int BWD     = 1000,
    parameter int LAT     = 40,
    parameter int SEED    = 1,
    parameter int OCN     = 7
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            ld,
    input  logic            s_axi_awvalid,
    output logic            s_axi_awready,
    input  logic [11:0]     s_axi_awaddr,
    input  logic            s_axi_wvalid,
    output logic            s_axi_wready,
    input  logic [31:0]     s_axi_wdata,
    input  logic [3:0]      s_axi_wstrb,
    output logic            s_axi_bvalid,
    input  logic            s_axi_bready,
    output logic [1:0]      s_axi_bresp,
    input  logic            s_axi_arvalid,
    output logic            s_axi_arready,
    input  logic [11:0]     s_axi_araddr,
    output logic            s_axi_rvalid,
    input  logic            s_axi_rready,
    output logic [31:0]     s_axi_rdata,
    output logic [1:0]      s_axi_rresp,
    /* verilator lint_off SYMRSVDWORD */
    output logic            interrupt,
    /* verilator lint_on SYMRSVDWORD */
    input  logic [AW-1:0]   peek_addr,
    output logic [511:0]    peek_data,
    output logic [4*32-1:0] st_rbeats,
    output logic [4*32-1:0] st_writes,
    output logic [4*32-1:0] st_maxq
);
    logic [3:0]       arv, arr, rv, rr, rl, awv, awr, wv, wr, wl, bv, br;
    logic [4*64-1:0]  ara, awa, ws;
    logic [4*8-1:0]   arl, awl;
    logic [4*3-1:0]   ars, aws;
    logic [4*2-1:0]   arb, ari, ri, rs, awb, awi, bs, bi;
    logic [4*512-1:0] rd, wd;

    accel_axi #(.NL(NL), .NV(NV), .K(K), .PMAX(PMAX), .AW(AW), .WPL(WPL), .KVBASE(KVBASE), .AUXBASE(AUXBASE),
               .OCN(OCN)) u_k (
        .clk, .rst_n, .s_axi_awvalid, .s_axi_awready, .s_axi_awaddr, .s_axi_wvalid, .s_axi_wready, .s_axi_wdata,
        .s_axi_wstrb, .s_axi_bvalid, .s_axi_bready, .s_axi_bresp, .s_axi_arvalid, .s_axi_arready, .s_axi_araddr,
        .s_axi_rvalid, .s_axi_rready, .s_axi_rdata, .s_axi_rresp, .interrupt,
        .m_axi_arvalid(arv), .m_axi_arready(arr), .m_axi_araddr(ara), .m_axi_arlen(arl), .m_axi_arsize(ars),
        .m_axi_arburst(arb), .m_axi_arid(ari), .m_axi_rvalid(rv), .m_axi_rready(rr), .m_axi_rdata(rd),
        .m_axi_rid(ri), .m_axi_rlast(rl), .m_axi_rresp(rs), .m_axi_awvalid(awv), .m_axi_awready(awr),
        .m_axi_awaddr(awa), .m_axi_awlen(awl), .m_axi_awsize(aws), .m_axi_awburst(awb), .m_axi_awid(awi),
        .m_axi_wvalid(wv), .m_axi_wready(wr), .m_axi_wdata(wd), .m_axi_wstrb(ws), .m_axi_wlast(wl),
        .m_axi_bvalid(bv), .m_axi_bready(br), .m_axi_bresp(bs), .m_axi_bid(bi)
    );

    for (genvar b = 0; b < 4; b++) begin : bank
        logic [511:0] pk;
        axi_mem_model #(.AW(AW), .BASEW(58'(b + 1) << 26), .LAT(LAT), .WLAT(30), .BWN(BWN), .BWD(BWD), .ID(b),
                        .SEED(SEED)) u_mem (
            .clk, .rst_n, .ld, .arvalid(arv[b]), .arready(arr[b]), .araddr(ara[b*64 +: 64]), .arlen(arl[b*8 +: 8]),
            .arsize(ars[b*3 +: 3]), .arburst(arb[b*2 +: 2]), .arid(ari[b*2 +: 2]), .rvalid(rv[b]), .rready(rr[b]),
            .rdata(rd[b*512 +: 512]), .rid(ri[b*2 +: 2]), .rlast(rl[b]), .rresp(rs[b*2 +: 2]),
            .awvalid(awv[b]), .awready(awr[b]), .awaddr(awa[b*64 +: 64]), .awlen(awl[b*8 +: 8]),
            .awsize(aws[b*3 +: 3]), .awburst(awb[b*2 +: 2]), .awid(awi[b*2 +: 2]), .wvalid(wv[b]), .wready(wr[b]),
            .wdata(wd[b*512 +: 512]), .wstrb(ws[b*64 +: 64]), .wlast(wl[b]), .bvalid(bv[b]), .bready(br[b]),
            .bresp(bs[b*2 +: 2]), .bid(bi[b*2 +: 2]), .peek_addr, .peek_data(pk),
            .st_rbeats(st_rbeats[b*32 +: 32]), .st_writes(st_writes[b*32 +: 32]), .st_maxq(st_maxq[b*32 +: 32])
        );
        if (b == 0) begin : pk0
            assign peek_data = pk;
        end else begin : pkn
            wire unused_pk = &{1'b0, pk};
        end
    end
endmodule
