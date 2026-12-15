// B1 axi_mem_model (SIMULATION only): an AXI4 slave DDR bank for testing accel_axi the way the Vitis shell will
// drive it, harder than ddr_model:
//   * ARREADY / AWREADY / WREADY drop at random (LFSR); AR / AW / W accepted in any order relative to each other
//   * read data LAT cycles after AR, at BWN/BWD beats per cycle, R beats of different IDs interleaved at random
//     beat by beat (AXI allows it), in order within an ID
//   * a write becomes visible WLAT cycles after AW and W have both arrived, and its B response comes only then;
//     a read served earlier returns the old data (so a master that does not wait for B reads stale KV)
//   * protocol checks: 64-byte beats, INCR, len <= 64, no 4 KB crossing, address inside the window
//     [BASEW, BASEW + 2^AW) words, single-beat writes with WLAST
// ld loads $IMGDIR/ddr<ID>.hex (word addresses relative to BASEW); peek_* reads a word for the testbench.
/* verilator lint_off UNSIGNED */   // BASEW = 0 makes the window checks constant
module axi_mem_model #(
    parameter int          AW    = 18,
    parameter logic [57:0] BASEW = '0,
    parameter int          LAT   = 40,
    parameter int          WLAT  = 30,
    parameter int          BWN   = 1000,
    parameter int          BWD   = 1000,
    parameter int          ID    = 0,
    parameter int          SEED  = 1
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          ld,
    input  logic          arvalid,
    output logic          arready,
    input  logic [63:0]   araddr,
    input  logic [7:0]    arlen,
    input  logic [2:0]    arsize,
    input  logic [1:0]    arburst,
    input  logic [1:0]    arid,
    output logic          rvalid,
    input  logic          rready,
    output logic [511:0]  rdata,
    output logic [1:0]    rid,
    output logic          rlast,
    output logic [1:0]    rresp,
    input  logic          awvalid,
    output logic          awready,
    input  logic [63:0]   awaddr,
    input  logic [7:0]    awlen,
    input  logic [2:0]    awsize,
    input  logic [1:0]    awburst,
    input  logic [1:0]    awid,
    input  logic          wvalid,
    output logic          wready,
    input  logic [511:0]  wdata,
    input  logic [63:0]   wstrb,
    input  logic          wlast,
    output logic          bvalid,
    input  logic          bready,
    output logic [1:0]    bresp,
    output logic [1:0]    bid,
    input  logic [AW-1:0] peek_addr,
    output logic [511:0]  peek_data,
    output logic [31:0]   st_rbeats,
    output logic [31:0]   st_writes,
    output logic [31:0]   st_maxq
);
    localparam int QD = 16;
    logic [511:0] mem [2 ** AW];
    string        imgdir;
    logic [31:0]  lfsr, now;
    logic [31:0]  bucket;

    assign peek_data = mem[peek_addr];
    assign rresp     = 2'd0;
    assign bresp     = 2'd0;

    always @(posedge clk) if (ld) begin
        if (!$value$plusargs("IMGDIR=%s", imgdir)) $error("axi_mem_model: no +IMGDIR=");
        $readmemh($sformatf("%s/ddr%0d.hex", imgdir, ID), mem);
    end

    // ---------------------------------------------------------------- per-ID read queues
    logic [AW-1:0] qa  [4][QD];
    logic [6:0]    qn  [4][QD];
    logic [31:0]   qt  [4][QD];
    logic [3:0]    qh  [4], qtl [4];
    logic [4:0]    qc  [4];
    logic [6:0]    beat [4];
    logic          r_on;
    logic [1:0]    r_id;

    assign arready = lfsr[1:0] != 2'b00 && qc[arid] != 5'(QD);
    assign rvalid  = r_on;
    assign rid     = r_id;
    assign rdata   = mem[qa[r_id][qh[r_id]] + AW'(beat[r_id])];
    assign rlast   = 7'(beat[r_id] + 7'd1) == qn[r_id][qh[r_id]];

    // ---------------------------------------------------------------- writes: AW / W queues, then delayed apply + B
    logic [AW-1:0]  awq [QD];
    logic [511:0]   wdq [QD];
    logic [63:0]    wsq [QD];
    logic [3:0]     awh, awt, wh, wt;
    logic [4:0]     awc, wc;
    logic [AW-1:0]  pa  [QD];
    logic [511:0]   pd  [QD];
    logic [63:0]    ps  [QD];
    logic [31:0]    pt  [QD];
    logic [1:0]     pid [QD];
    logic [1:0]     awidq [QD];
    logic [3:0]     ph, ptl;
    logic [4:0]     pc;
    logic [3:0]     bq;                  // B responses waiting
    logic [1:0]     bidq [QD];
    logic [3:0]     bh, bt;

    assign awready = lfsr[3:2] != 2'b00 && awc != 5'(QD);
    assign wready  = lfsr[5:4] != 2'b00 && wc != 5'(QD);
    assign bvalid  = bq != '0 && lfsr[6];
    assign bid     = bidq[bh];

    logic [1:0] pick;
    logic       found;
    always_comb begin
        found = 1'b0;
        pick  = '0;
        for (int k = 0; k < 4; k++) begin
            int i;
            i = (32'(lfsr[9:8]) + k) % 4;
            // the ID whose burst ends this cycle is skipped: its queue head moves only at the edge
            if (!found && qc[i] != '0 && now >= qt[i][qh[i]] && !(r_on && rready && rlast && 32'(r_id) == i)) begin
                found = 1'b1;
                pick  = 2'(i);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lfsr      <= 32'(SEED) * 32'h9E3779B9 + 32'(ID) + 1;
            now       <= '0;
            bucket    <= '0;
            r_on      <= 1'b0;
            awh <= '0; awt <= '0; awc <= '0; wh <= '0; wt <= '0; wc <= '0;
            ph <= '0; ptl <= '0; pc <= '0; bq <= '0; bh <= '0; bt <= '0;
            st_rbeats <= '0;
            st_writes <= '0;
            st_maxq   <= '0;
            for (int i = 0; i < 4; i++) begin
                qh[i] <= '0; qtl[i] <= '0; qc[i] <= '0; beat[i] <= '0;
            end
        end else begin
            lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            now  <= now + 1;
            // AR
            if (arvalid && arready) begin
                if (araddr[5:0] != 0 || arsize != 3'd6 || arburst != 2'd1) $error("axi_mem_model: bad AR attributes");
                if (32'(araddr[11:6]) + 32'(arlen) > 63) $error("axi_mem_model: burst crosses 4 KB");
                if (araddr[63:6] < BASEW || araddr[63:6] + 58'(arlen) >= BASEW + (58'(1) << AW))
                    $error("axi_mem_model: read outside the window: %h", araddr);
                qa[arid][qtl[arid]] <= AW'(araddr[63:6] - BASEW);
                qn[arid][qtl[arid]] <= 7'(arlen) + 7'd1;
                qt[arid][qtl[arid]] <= now + 32'(LAT);
                qtl[arid] <= qtl[arid] + 4'd1;
            end
            // R: bandwidth bucket, a new beat when none is presented
            begin
                logic take, give;
                take = r_on && rready;
                give = (!r_on || take) && found && bucket >= 32'(BWD);
                if (take) begin
                    st_rbeats <= st_rbeats + 1;
                    if (rlast) begin
                        beat[r_id] <= '0;
                        qh[r_id]   <= qh[r_id] + 4'd1;
                    end else begin
                        beat[r_id] <= beat[r_id] + 7'd1;
                    end
                end
                if (give) begin
                    r_on <= 1'b1;
                    r_id <= pick;
                end else if (take) begin
                    r_on <= 1'b0;
                end
                bucket <= ((give ? bucket - 32'(BWD) : bucket) + 32'(BWN) > 32'(2 * BWD)) ? 32'(2 * BWD)
                        : (give ? bucket - 32'(BWD) : bucket) + 32'(BWN);
                for (int i = 0; i < 4; i++)
                    qc[i] <= qc[i] + 5'(arvalid && arready && 32'(arid) == i)
                                   - 5'(take && rlast && 32'(r_id) == i);
            end
            // AW / W
            if (awvalid && awready) begin
                if (awaddr[5:0] != 0 || awsize != 3'd6 || awburst != 2'd1 || awlen != 8'd0)
                    $error("axi_mem_model: bad AW attributes");
                if (awaddr[63:6] < BASEW || awaddr[63:6] >= BASEW + (58'(1) << AW))
                    $error("axi_mem_model: write outside the window: %h", awaddr);
                awq[awt]   <= AW'(awaddr[63:6] - BASEW);
                awidq[awt] <= awid;
                awt <= awt + 4'd1;
            end
            if (wvalid && wready) begin
                if (!wlast) $error("axi_mem_model: WLAST low on a single-beat write");
                wdq[wt] <= wdata;
                wsq[wt] <= wstrb;
                wt <= wt + 4'd1;
            end
            begin
                logic pair, apply, bpop;
                pair  = awc != '0 && wc != '0 && pc != 5'(QD);
                apply = pc != '0 && now >= pt[ph];
                bpop  = bvalid && bready;
                if (pair) begin
                    pa[ptl]  <= awq[awh];
                    pid[ptl] <= awidq[awh];
                    pd[ptl]  <= wdq[wh];
                    ps[ptl]  <= wsq[wh];
                    pt[ptl]  <= now + 32'(WLAT);
                    ptl <= ptl + 4'd1;
                    awh <= awh + 4'd1;
                    wh  <= wh + 4'd1;
                end
                awc <= awc + 5'(awvalid && awready) - 5'(pair);
                wc  <= wc + 5'(wvalid && wready) - 5'(pair);
                if (apply) begin
                    for (int b = 0; b < 64; b++)
                        if (ps[ph][b]) mem[pa[ph]][8 * b +: 8] <= pd[ph][8 * b +: 8];
                    bidq[bt] <= pid[ph];
                    bt <= bt + 4'd1;
                    ph <= ph + 4'd1;
                    st_writes <= st_writes + 1;
                end
                pc <= pc + 5'(pair) - 5'(apply);
                bq <= bq + 4'(apply) - 4'(bpop);
                if (bpop) bh <= bh + 4'd1;
            end
            for (int i = 0; i < 4; i++) if (32'(qc[i]) > st_maxq) st_maxq <= 32'(qc[i]);
        end
    end
endmodule
