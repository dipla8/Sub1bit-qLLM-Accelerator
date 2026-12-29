// The board top accel_u250 on 4 simulated DDR banks, driven the way the host program drives the card:
//   "The capital of France is" -> one generated token, compared with the golden model and shown as text.
// Made for the Vivado simulator (plain SystemVerilog). Images and tables: paris_data.py -> +IMGDIR=<dir>.
// Its header says what is real in this model and what is not (one layer, steered to Qwen3's own hidden state).
`timescale 1ns / 1ps
module accel_paris_tb;
    localparam int NL = 1, NV = 1152, PMAX = 64, AW = 17, KVBASE = 24576, AUXBASE = 32768, IOW = 122880, OCN = 7;
    localparam int NPW = NL * 576 + NL * 640 + NL * 128 + 64 + NL * 8, OO = NPW + PMAX / 16;

    // ---------------------------------------------------------------- what to look at first in the waveform
    logic         ap_clk = 1'b0, ap_rst_n = 1'b0;
    logic [127:0] host_step   = "reset";          // what the host is doing                      (radix: ASCII)
    logic [127:0] token_in    = "";               // the prompt token the accelerator works on   (radix: ASCII)
    logic [127:0] token_out   = "";               // the token the hardware chose                (radix: ASCII)
    int           cycles      = 0;
    logic         pass        = 1'b0;

    always #1.6665 ap_clk = ~ap_clk;              // 300 MHz
    always @(posedge ap_clk) cycles <= cycles + 1;

    // ---------------------------------------------------------------- device under test
    logic         awvalid = 0, awready, wvalid = 0, wready, bvalid, bready = 0, arvalid = 0, arready, rvalid, rready = 0;
    logic [11:0]  awaddr = 0, araddr = 0;
    logic [31:0]  wdata = 0, rdata;
    logic [1:0]   bresp, rresp;
    logic         interrupt, ld = 0;

    logic [3:0]   m_arv, m_arr, m_rv, m_rr, m_rl, m_awv, m_awr, m_wv, m_wr, m_wl, m_bv, m_br;
    logic [63:0]  m_ara [4], m_awa [4], m_ws [4];
    logic [7:0]   m_arn [4], m_awn [4];
    logic [2:0]   m_ars [4], m_aws [4];
    logic [1:0]   m_arb [4], m_ari [4], m_ri [4], m_rs [4], m_awb [4], m_awi [4], m_bs [4], m_bi [4];
    logic [511:0] m_rd [4], m_wd [4];

`define BANK(P, B) \
        .m``P``_axi_awvalid(m_awv[B]), .m``P``_axi_awready(m_awr[B]), .m``P``_axi_awaddr(m_awa[B]), .m``P``_axi_awlen(m_awn[B]), \
        .m``P``_axi_awsize(m_aws[B]), .m``P``_axi_awburst(m_awb[B]), .m``P``_axi_awid(m_awi[B]), .m``P``_axi_wvalid(m_wv[B]), \
        .m``P``_axi_wready(m_wr[B]), .m``P``_axi_wdata(m_wd[B]), .m``P``_axi_wstrb(m_ws[B]), .m``P``_axi_wlast(m_wl[B]), \
        .m``P``_axi_bvalid(m_bv[B]), .m``P``_axi_bready(m_br[B]), .m``P``_axi_bresp(m_bs[B]), .m``P``_axi_bid(m_bi[B]), \
        .m``P``_axi_arvalid(m_arv[B]), .m``P``_axi_arready(m_arr[B]), .m``P``_axi_araddr(m_ara[B]), .m``P``_axi_arlen(m_arn[B]), \
        .m``P``_axi_arsize(m_ars[B]), .m``P``_axi_arburst(m_arb[B]), .m``P``_axi_arid(m_ari[B]), .m``P``_axi_rvalid(m_rv[B]), \
        .m``P``_axi_rready(m_rr[B]), .m``P``_axi_rdata(m_rd[B]), .m``P``_axi_rlast(m_rl[B]), .m``P``_axi_rresp(m_rs[B]), \
        .m``P``_axi_rid(m_ri[B])

    accel_u250 #(.NL(NL), .NV(NV), .PMAX(PMAX), .AW(AW), .KVBASE(KVBASE), .AUXBASE(AUXBASE), .OCN(OCN)) dut (
        .ap_clk, .ap_rst_n, .interrupt,
        .s_axi_control_awvalid(awvalid), .s_axi_control_awready(awready), .s_axi_control_awaddr(awaddr),
        .s_axi_control_wvalid(wvalid), .s_axi_control_wready(wready), .s_axi_control_wdata(wdata),
        .s_axi_control_wstrb(4'hF), .s_axi_control_bvalid(bvalid), .s_axi_control_bready(bready),
        .s_axi_control_bresp(bresp), .s_axi_control_arvalid(arvalid), .s_axi_control_arready(arready),
        .s_axi_control_araddr(araddr), .s_axi_control_rvalid(rvalid), .s_axi_control_rready(rready),
        .s_axi_control_rdata(rdata), .s_axi_control_rresp(rresp),
        `BANK(00, 0), `BANK(01, 1), `BANK(02, 2), `BANK(03, 3)
    );

    // ---------------------------------------------------------------- 4 DDR banks at the byte addresses (b + 1) << 32
    logic [AW-1:0] peek_addr = 0;
    logic [511:0]  peek [4];
    for (genvar b = 0; b < 4; b++) begin : bank
        logic [31:0] st_rbeats, st_writes, st_maxq;
        axi_mem_model #(.AW(AW), .BASEW(58'(b + 1) << 26), .LAT(40), .WLAT(30), .BWN(1000), .BWD(1000), .ID(b), .SEED(1)) u_mem (
            .clk(ap_clk), .rst_n(ap_rst_n), .ld, .arvalid(m_arv[b]), .arready(m_arr[b]), .araddr(m_ara[b]), .arlen(m_arn[b]),
            .arsize(m_ars[b]), .arburst(m_arb[b]), .arid(m_ari[b]), .rvalid(m_rv[b]), .rready(m_rr[b]), .rdata(m_rd[b]),
            .rid(m_ri[b]), .rlast(m_rl[b]), .rresp(m_rs[b]), .awvalid(m_awv[b]), .awready(m_awr[b]), .awaddr(m_awa[b]),
            .awlen(m_awn[b]), .awsize(m_aws[b]), .awburst(m_awb[b]), .awid(m_awi[b]), .wvalid(m_wv[b]), .wready(m_wr[b]),
            .wdata(m_wd[b]), .wstrb(m_ws[b]), .wlast(m_wl[b]), .bvalid(m_bv[b]), .bready(m_br[b]), .bresp(m_bs[b]),
            .bid(m_bi[b]), .peek_addr, .peek_data(peek[b]), .st_rbeats, .st_writes, .st_maxq
        );
    end

    // ---------------------------------------------------------------- the host
    string        dir;
    logic [31:0]  run [16];                       // [0] prompt length, [1] golden answer, [2 ..] prompt rows
    logic [31:0]  vid [NV];                       // row -> Qwen token id
    logic [127:0] vtx [NV];                       // row -> its text

    function automatic string trim(input logic [127:0] t);          // a 16-character table entry as a string
        string s;
        int    n = 16;
        while (n > 0 && t[(16 - n) * 8 +: 8] == " ") n--;
        s = "";
        for (int i = 0; i < n; i++) s = {s, string'(t[(15 - i) * 8 +: 8])};
        return s;
    endfunction

    task automatic lite_write(input logic [11:0] a, input logic [31:0] d);
        awaddr <= a; wdata <= d; awvalid <= 1; wvalid <= 1; bready <= 1;
        do @(posedge ap_clk); while (!(awready && wready));
        awvalid <= 0; wvalid <= 0;
        do @(posedge ap_clk); while (!bvalid);
        bready <= 0;
    endtask
    task automatic lite_read(input logic [11:0] a, output logic [31:0] d);
        araddr <= a; arvalid <= 1; rready <= 1;
        do @(posedge ap_clk); while (!arready);
        arvalid <= 0;
        do @(posedge ap_clk); while (!rvalid);
        d = rdata;
        rready <= 0;
    endtask

    initial begin
        logic [31:0]  ctrl, n, id;
        string        s;
        if (!$value$plusargs("IMGDIR=%s", dir)) $fatal(1, "no +IMGDIR=<folder made by paris_data.py>");
        $readmemh({dir, "/run.hex"}, run);
        $readmemh({dir, "/vocab_id.hex"}, vid);
        $readmemh({dir, "/vocab_txt.hex"}, vtx);
        s = "";
        for (int i = 0; i < int'(run[0]); i++) s = {s, trim(vtx[run[2 + i]])};
        $display("\n  prompt: \"%s\" (%0d tokens)", s, run[0]);

        host_step <= "fill the DDR";
        @(posedge ap_clk) ld <= 1;
        @(posedge ap_clk) ld <= 0;
        repeat (10) @(posedge ap_clk);
        ap_rst_n <= 1;
        repeat (10) @(posedge ap_clk);

        host_step <= "write registers";
        lite_write(12'h04, 1);                                            // interrupt on done
        lite_write(12'h08, 1);
        lite_write(12'h10, run[0]);                                       // prompt length
        lite_write(12'h18, 1);                                            // tokens to generate
        lite_write(12'h20, 32'h3FFFF);                                    // no end token
        lite_write(12'h28, 1);                                            // first run: load parameters + on-chip weights
        for (int b = 0; b < 4; b++) begin
            lite_write(12'(12'h30 + 12 * b), 0);                          // bank b's buffer address
            lite_write(12'(12'h34 + 12 * b), 32'(b + 1));
        end
        lite_write(12'h60, 32'(IOW * 64));                                // io buffer, in bank 0
        lite_write(12'h64, 1);
        host_step <= "ap_start";
        lite_write(12'h00, 1);
        $display("  %8d cycles: ap_start", cycles);

        host_step <= "wait for the irq";
        while (!interrupt) @(posedge ap_clk);
        host_step <= "read the result";
        $display("  %8d cycles: interrupt, run done", cycles);
        lite_read(12'h00, ctrl);
        peek_addr <= AW'(IOW + OO);
        repeat (2) @(posedge ap_clk);
        n = peek[0][31:0];
        peek_addr <= AW'(IOW + OO + 1);
        repeat (2) @(posedge ap_clk);
        id = peek[0][31:0];
        pass <= ctrl[1] && n == 1 && id == run[1];
        repeat (20) @(posedge ap_clk);
        host_step <= pass ? "PASS" : "FAIL";
        $display("\n  \"%s\" ->\"%s\"   (Qwen token %0d)", s, id < NV ? trim(vtx[id]) : "?", id < NV ? vid[id] : 0);
        $display("  %s: %0d token written to DDR, row %0d, golden model says row %0d\n", pass ? "PASS" : "FAIL", n, id, run[1]);
        repeat (5) @(posedge ap_clk);
        $finish;
    end

    // ---------------------------------------------------------------- progress, read from inside the accelerator
    always @(posedge ap_clk) begin
        if (dut.u_kernel.u_core.l_valid && dut.u_kernel.u_core.l_ready) begin
            token_in <= vtx[run[2 + int'(dut.u_kernel.u_core.l_pos)]];
            $display("  %8d cycles: layer starts on token %0d \"%s\"", cycles, dut.u_kernel.u_core.l_pos,
                     trim(vtx[run[2 + int'(dut.u_kernel.u_core.l_pos)]]));
        end
        if (dut.u_kernel.u_core.h_valid && dut.u_kernel.u_core.h_ready) $display("  %8d cycles: lm_head starts", cycles);
        if (dut.u_kernel.u_core.hr_valid && dut.u_kernel.u_core.hr_ready) begin
            token_out <= vtx[dut.u_kernel.u_core.hr_id];
            $display("  %8d cycles: lm_head chose \"%s\"", cycles, trim(vtx[dut.u_kernel.u_core.hr_id]));
        end
    end

    initial begin
        #20ms;
        $display("  FAIL: no interrupt after 20 ms");
        $finish;
    end
endmodule
