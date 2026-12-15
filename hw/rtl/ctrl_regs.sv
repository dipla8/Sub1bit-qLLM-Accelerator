// B1 ctrl_regs: the kernel's AXI4-Lite control slave, Vitis ap_ctrl_hs register map (board/u250/kernel.xml):
//   0x00 CTRL  [0] ap_start (host writes 1; cleared by the kernel at ap_ready) [1] ap_done (clear on read)
//              [2] ap_idle [3] ap_ready (clear on read)
//   0x04 GIE   [0] global interrupt enable      0x08 IER [0] done [1] ready     0x0C ISR (write 1 toggles)
//   0x10 plen  0x18 max_new  0x20 eos  0x28 flags ([0] load the parameter memories from the io buffer first)
//   0x30/0x34 bank0 (lo/hi)  0x3C/0x40 bank1  0x48/0x4C bank2  0x54/0x58 bank3  0x60/0x64 io (64-bit buffer addresses)
// One transaction at a time (AW and W taken together, then B; AR then R), as the Vitis shell drives it.
module ctrl_regs (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          s_axi_awvalid,
    output logic          s_axi_awready,
    input  logic [11:0]   s_axi_awaddr,
    input  logic          s_axi_wvalid,
    output logic          s_axi_wready,
    input  logic [31:0]   s_axi_wdata,
    input  logic [3:0]    s_axi_wstrb,
    output logic          s_axi_bvalid,
    input  logic          s_axi_bready,
    output logic [1:0]    s_axi_bresp,
    input  logic          s_axi_arvalid,
    output logic          s_axi_arready,
    input  logic [11:0]   s_axi_araddr,
    output logic          s_axi_rvalid,
    input  logic          s_axi_rready,
    output logic [31:0]   s_axi_rdata,
    output logic [1:0]    s_axi_rresp,
    /* verilator lint_off SYMRSVDWORD */
    output logic          interrupt,          // the Vitis name
    /* verilator lint_on SYMRSVDWORD */
    // kernel side
    output logic          ap_start,         // level, until ap_ready
    input  logic          ap_done,          // pulse: the run finished (also ap_ready)
    input  logic          ap_idle,
    output logic [31:0]   plen,
    output logic [31:0]   max_new,
    output logic [31:0]   eos,
    output logic [31:0]   flags,
    output logic [63:0]   bank0,
    output logic [63:0]   bank1,
    output logic [63:0]   bank2,
    output logic [63:0]   bank3,
    output logic [63:0]   io
);
    logic       done_r, ready_r, gie;
    logic [1:0] ier, isr;
    logic       wtake, rtake;

    assign s_axi_awready = wtake;
    assign s_axi_wready  = wtake;
    assign wtake         = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
    assign s_axi_bresp   = 2'd0;
    assign s_axi_arready = rtake;
    assign rtake         = s_axi_arvalid && !s_axi_rvalid;
    assign s_axi_rresp   = 2'd0;
    assign interrupt     = gie && |(isr & ier);

    function automatic logic [31:0] merge(input logic [31:0] old, input logic [31:0] d, input logic [3:0] be);
        for (int b = 0; b < 4; b++) if (be[b]) old[8 * b +: 8] = d[8 * b +: 8];
        return old;
    endfunction

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ap_start     <= 1'b0;
            done_r       <= 1'b0;
            ready_r      <= 1'b0;
            gie          <= 1'b0;
            ier          <= '0;
            isr          <= '0;
            s_axi_bvalid <= 1'b0;
            s_axi_rvalid <= 1'b0;
            flags        <= '0;
        end else begin
            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
            if (ap_done) begin
                ap_start <= 1'b0;
                done_r   <= 1'b1;
                ready_r  <= 1'b1;
                isr      <= isr | ier;
            end
            if (wtake) begin
                s_axi_bvalid <= 1'b1;
                case (s_axi_awaddr)
                    12'h00: if (s_axi_wstrb[0] && s_axi_wdata[0] && ap_idle) ap_start <= 1'b1;
                    12'h04: if (s_axi_wstrb[0]) gie <= s_axi_wdata[0];
                    12'h08: if (s_axi_wstrb[0]) ier <= s_axi_wdata[1:0];
                    12'h0C: if (s_axi_wstrb[0]) isr <= isr ^ s_axi_wdata[1:0];
                    12'h10: plen          <= merge(plen, s_axi_wdata, s_axi_wstrb);
                    12'h18: max_new       <= merge(max_new, s_axi_wdata, s_axi_wstrb);
                    12'h20: eos           <= merge(eos, s_axi_wdata, s_axi_wstrb);
                    12'h28: flags         <= merge(flags, s_axi_wdata, s_axi_wstrb);
                    12'h30: bank0[31:0]   <= merge(bank0[31:0], s_axi_wdata, s_axi_wstrb);
                    12'h34: bank0[63:32]  <= merge(bank0[63:32], s_axi_wdata, s_axi_wstrb);
                    12'h3C: bank1[31:0]   <= merge(bank1[31:0], s_axi_wdata, s_axi_wstrb);
                    12'h40: bank1[63:32]  <= merge(bank1[63:32], s_axi_wdata, s_axi_wstrb);
                    12'h48: bank2[31:0]   <= merge(bank2[31:0], s_axi_wdata, s_axi_wstrb);
                    12'h4C: bank2[63:32]  <= merge(bank2[63:32], s_axi_wdata, s_axi_wstrb);
                    12'h54: bank3[31:0]   <= merge(bank3[31:0], s_axi_wdata, s_axi_wstrb);
                    12'h58: bank3[63:32]  <= merge(bank3[63:32], s_axi_wdata, s_axi_wstrb);
                    12'h60: io[31:0]      <= merge(io[31:0], s_axi_wdata, s_axi_wstrb);
                    12'h64: io[63:32]     <= merge(io[63:32], s_axi_wdata, s_axi_wstrb);
                    default: ;
                endcase
            end
            if (rtake) begin
                s_axi_rvalid <= 1'b1;
                case (s_axi_araddr)
                    12'h00: begin
                        s_axi_rdata <= {28'd0, ready_r, ap_idle, done_r, ap_start};
                        done_r      <= 1'b0;
                        ready_r     <= 1'b0;
                    end
                    12'h04:  s_axi_rdata <= {31'd0, gie};
                    12'h08:  s_axi_rdata <= {30'd0, ier};
                    12'h0C:  s_axi_rdata <= {30'd0, isr};
                    12'h10:  s_axi_rdata <= plen;
                    12'h18:  s_axi_rdata <= max_new;
                    12'h20:  s_axi_rdata <= eos;
                    12'h28:  s_axi_rdata <= flags;
                    12'h30:  s_axi_rdata <= bank0[31:0];
                    12'h34:  s_axi_rdata <= bank0[63:32];
                    12'h3C:  s_axi_rdata <= bank1[31:0];
                    12'h40:  s_axi_rdata <= bank1[63:32];
                    12'h48:  s_axi_rdata <= bank2[31:0];
                    12'h4C:  s_axi_rdata <= bank2[63:32];
                    12'h54:  s_axi_rdata <= bank3[31:0];
                    12'h58:  s_axi_rdata <= bank3[63:32];
                    12'h60:  s_axi_rdata <= io[31:0];
                    12'h64:  s_axi_rdata <= io[63:32];
                    default: s_axi_rdata <= '0;
                endcase
            end
        end
    end
endmodule
