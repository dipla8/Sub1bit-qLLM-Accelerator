// The lm_head alone on its real input for "The capital of France is": 1,152 real Qwen3-1.7B rows over 4 channels, the
// answer compared with the golden model and shown as text. The device under test is the module `lm_head`: the RTL, or
// Vivado's netlist of it after synthesis (post-synthesis simulation), with the same testbench.
// Files: paris_data.py -> +IMGDIR=<dir>.
`timescale 1ns / 1ps
module lmhead_paris_tb;
    localparam int NV = 1152, NR = NV / 4, K = 64;

    logic         clk = 1'b0, rst_n = 1'b0;
    logic [127:0] step = "reset";                 // radix: ASCII
    logic [127:0] token_out = "";                 // radix: ASCII
    int           cycles = 0;
    logic         pass = 1'b0;
    always #1.6665 clk = ~clk;                    // 300 MHz
    always @(posedge clk) cycles <= cycles + 1;

    logic          x_valid = 0, x_ready, m_valid, m_ready = 0;
    logic [511:0]  x_h = 0;
    logic [3:0]    p_valid = 0, p_ready, c_valid, c_ready = 0, r_valid = 0, r_ready;
    logic [2047:0] p_data = 0, r_data = 0;
    logic [31:0]   p_a = 0;
    logic [71:0]   c_idx, r_idx = 0;
    logic [63:0]   r_scale = 0;
    logic [17:0]   m_idx;

`ifdef POSTSYNTH
    lm_head dut (                                 // Vivado's netlist: its parameters are fixed
`else
    lm_head #(.NV(NV)) dut (
`endif
                 .clk, .rst_n, .x_valid, .x_ready, .x_h, .p_valid, .p_ready, .p_data, .p_a, .c_valid, .c_ready, .c_idx,
                 .r_valid, .r_ready, .r_data, .r_scale, .r_idx, .m_valid, .m_ready, .m_idx);

    string        dir;
    logic [31:0]  run [16], vid [NV];
    logic [127:0] vtx [NV];
    logic [511:0] xm [64];
    logic         go = 0;
    initial begin
        if (!$value$plusargs("IMGDIR=%s", dir)) $fatal(1, "no +IMGDIR=<folder made by paris_data.py>");
        $readmemh({dir, "/run.hex"}, run);
        $readmemh({dir, "/vocab_id.hex"}, vid);
        $readmemh({dir, "/vocab_txt.hex"}, vtx);
        $readmemh({dir, "/lm_x.hex"}, xm);
        repeat (100) @(posedge clk);              // a netlist's registers are held for the first 100 ns (glbl.GSR)
        rst_n <= 1;
        repeat (10) @(posedge clk);
        step <= "scan all rows";
        go   <= 1;
        for (int i = 0; i < 64; i++) begin
            x_valid <= 1;
            x_h     <= xm[i];
            do @(posedge clk); while (!x_ready);
        end
        x_valid <= 0;
        m_ready <= 1;
        do @(posedge clk); while (!m_valid);
        m_ready   <= 0;
        token_out <= vtx[m_idx];
        pass      <= 32'(m_idx) == run[1];
        step      <= 32'(m_idx) == run[1] ? "PASS" : "FAIL";
        $display("\n  \"The capital of France is\" ->\"%s\"   (Qwen token %0d)", vtx[m_idx], vid[m_idx]);
        $display("  %s after %0d cycles: row %0d, golden model says row %0d\n", 32'(m_idx) == run[1] ? "PASS" : "FAIL", cycles, m_idx, run[1]);
        repeat (20) @(posedge clk);
        $finish;
    end

    for (genvar c = 0; c < 4; c++) begin : ch     // the channel's DDR: int4 rows in order, then the rows it asks for
        logic [511:0] pm [NR * 16], rm [NR * 32];
        logic [7:0]   am [NR];
        logic [15:0]  sm [NR];
        logic [17:0]  want [$];
        initial begin
            string d;
            void'($value$plusargs("IMGDIR=%s", d));
            $readmemh($sformatf("%s/lm_p%0d.hex", d, c), pm);
            $readmemh($sformatf("%s/lm_a%0d.hex", d, c), am);
            $readmemh($sformatf("%s/lm_r%0d.hex", d, c), rm);
            $readmemh($sformatf("%s/lm_s%0d.hex", d, c), sm);
            wait (go);
            for (int i = 0; i < NR * 16; i++) begin
                p_valid[c]          <= 1;
                p_data[c*512 +: 512] <= pm[i];
                p_a[c*8 +: 8]       <= am[i / 16];
                do @(posedge clk); while (!p_ready[c]);
            end
            p_valid[c] <= 0;
        end
        always @(posedge clk) begin
            c_ready[c] <= go;
            if (c_valid[c] && c_ready[c]) want.push_back(c_idx[c*18 +: 18]);
        end
        initial begin
            wait (go);
            for (int n = 0; n < K; n++) begin
                logic [17:0] id;
                while (want.size() == 0) @(posedge clk);
                id = want.pop_front();
                for (int j = 0; j < 32; j++) begin
                    r_valid[c]          <= 1;
                    r_data[c*512 +: 512] <= rm[int'(id >> 2) * 32 + j];
                    r_scale[c*16 +: 16] <= sm[id >> 2];
                    r_idx[c*18 +: 18]   <= id;
                    do @(posedge clk); while (!r_ready[c]);
                end
                r_valid[c] <= 0;
            end
        end
    end

    initial begin
        #1ms;
        $display("  FAIL: no answer after 1 ms");
        $finish;
    end
endmodule
