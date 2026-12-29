// L4 kv_cache: one DDR channel's share of the int8 KV cache (HPC KV heads per channel: Qwen3-1.7B has 8 KV heads
// on 4 channels -> 2). It appends the current token's K/V to DDR and streams a head's whole cache into attn_head.
//
// DDR layout (word addresses, 512-bit words), region of (layer L, local head j) at BASE + (L*HPC + j) * REG:
//   block b (tokens 16b .. 16b+15) = 65 words: [scale word][token 0: K0 K1 V0 V1][token 1: ...] ... [token 15: ...]
//   scale word: token r's {vs, ks} (bf16 each) at bits [32r +: 32] (ks low).  K0/K1 = lanes 0-63 / 64-127 (int8).
//   REG = PMAX/16 * 65 words (2.03 words of overhead per 128 data words; one burst reads data and scales together).
//
//   l_start      : a layer begins (layer, pos held for the whole layer): clears the new-token store
//   n_*          : the current token's K/V words from the engine's FWHT (KV mode): head n_head, K or V (n_isv),
//                  word n_w, with its bf16 scale. Always accepted.
//                  A head's 4 words + 2 scales complete -> 4 data words and 1 strobed scale-word write (wr_*)
//   a_*          : stream head a_head now. Tokens 0 .. pos-1 come from DDR in one burst (rq_*/rd_*; scale words are
//                  parsed here, data words go out with their own token's scale), then the current token from the
//                  store (waiting for it if the FWHT hasn't produced it yet), s_last on its final V word.
//   s_*          : the attn_head KV port (s_scale held on each word)
//   idle         : every head of this layer whose new token is complete has been written
// The write of token pos and the read of tokens < pos never touch the same words, and the next token reads this
// layer only after it has finished, so no ordering hazard exists between the two ports.
module kv_cache #(
    parameter int AW   = 20,
    parameter int HPC  = 2,
    parameter int NL   = 28,
    parameter int PMAX = 2048,
    parameter int BASE = 0,
    parameter int LW   = 5,
    parameter int PW   = 16
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         l_start,
    input  logic [LW-1:0]                layer,
    input  logic [PW-1:0]                pos,
    input  logic                         n_valid,
    output logic                         n_ready,
    input  logic [511:0]                 n_data,
    input  logic [15:0]                  n_scale,
    input  logic [(HPC > 1 ? $clog2(HPC) : 1)-1:0] n_head,
    input  logic                         n_isv,
    input  logic                         n_w,
    input  logic                         a_valid,
    output logic                         a_ready,
    input  logic [(HPC > 1 ? $clog2(HPC) : 1)-1:0] a_head,
    output logic                         s_valid,
    input  logic                         s_ready,
    output logic [511:0]                 s_data,
    output logic [15:0]                  s_scale,
    output logic                         s_last,
    output logic                         rq_valid,
    input  logic                         rq_ready,
    output logic [AW-1:0]                rq_addr,
    output logic [15:0]                  rq_len,
    input  logic                         rd_valid,
    output logic                         rd_ready,
    input  logic [511:0]                 rd_data,
    output logic                         wr_valid,
    input  logic                         wr_ready,
    output logic [AW-1:0]                wr_addr,
    output logic [511:0]                 wr_data,
    output logic [63:0]                  wr_strb,
    output logic                         idle
);
    localparam int HJW = (HPC > 1) ? $clog2(HPC) : 1;
    localparam int REG = PMAX / 16 * 65;

    initial assert (PMAX % 16 == 0 && 32'(NL * HPC) * REG < (1 << AW)) else $error("kv_cache: region does not fit");

    // ---------------------------------------------------------------- the current token's K/V (per head)
    logic [511:0] nt   [HPC][4];
    logic [15:0]  nks  [HPC], nvs [HPC];
    logic [3:0]   have [HPC];
    logic [HPC-1:0] written;
    assign n_ready = 1'b1;

    function automatic logic [AW-1:0] region(input logic [LW-1:0] l, input logic [HJW-1:0] j);
        return AW'(BASE + (32'(l) * HPC + 32'(j)) * REG);
    endfunction

    // ---------------------------------------------------------------- writer: 4 data words + the scale word
    logic [HJW-1:0] wj;
    logic [2:0]     wk;
    logic           wbusy;
    logic [3:0]     r16;
    assign r16      = pos[3:0];
    // The write port is registered (the bank address adder and the AXI port follow it). The block's address takes two
    // cycles to form, so the first word of a head waits for them.
    logic [AW-1:0]  wrg, wbl, wbase;
    logic [1:0]     wset;
    logic           wgo;
    assign wgo = wbusy && wset == 2'd2 && (!wr_valid || wr_ready);
    always_ff @(posedge clk) begin
        wrg   <= region(layer, wj);
        wbl   <= AW'((32'(pos) >> 4) * 65);
        wbase <= wrg + wbl;
        if (wgo) begin
            wr_addr <= wbase + ((wk == 3'd4) ? '0 : AW'(1 + 4 * 32'(r16) + 32'(wk)));
            wr_data <= (wk == 3'd4) ? (512'({nvs[wj], nks[wj]}) << (32 * 32'(r16))) : nt[wj][wk[1:0]];
            wr_strb <= (wk == 3'd4) ? (64'hF << (4 * 32'(r16))) : '1;
        end
        if (!rst_n)        wr_valid <= 1'b0;
        else if (wgo)      wr_valid <= 1'b1;
        else if (wr_ready) wr_valid <= 1'b0;
    end
    logic wr_done_all;
    assign idle = !wbusy && !wr_valid && wr_done_all;
    always_comb begin
        wr_done_all = 1'b1;
        for (int j = 0; j < HPC; j++) if (have[j] == 4'hF && !written[j]) wr_done_all = 1'b0;
    end

    // ---------------------------------------------------------------- reader / stream
    typedef enum logic [1:0] {AIDLE, AREQ, ADDR, ANEW} ast_t;
    ast_t           ast;
    logic [HJW-1:0] aj;
    logic [15:0]    alen, acnt;
    logic [6:0]     bi;                  // word index inside a block (0 = scale word)
    logic [511:0]   sc;
    logic [1:0]     nw;
    logic [3:0]     tr;
    logic [1:0]     tw;
    assign a_ready  = ast == AIDLE;
    assign rq_valid = ast == AREQ;
    assign rq_len   = alen;
    assign tr       = 4'((32'(bi) - 1) >> 2);
    assign tw       = 2'(32'(bi) - 1);

    always_comb begin
        s_valid  = 1'b0;
        s_data   = rd_data;
        s_scale  = '0;
        s_last   = 1'b0;
        rd_ready = 1'b0;
        if (ast == ADDR) begin
            rd_ready = (bi == '0) ? 1'b1 : s_ready;
            s_valid  = rd_valid && bi != '0;
            s_scale  = sc[32 * 32'(tr) + ((tw >= 2'd2) ? 16 : 0) +: 16];
        end else if (ast == ANEW) begin
            s_valid = have[aj][nw];
            s_data  = nt[aj][nw];
            s_scale = (nw >= 2'd2) ? nvs[aj] : nks[aj];
            s_last  = nw == 2'd3;
        end
    end

    always_ff @(posedge clk) begin
        if (n_valid) begin
            nt[n_head][{n_isv, n_w}] <= n_data;
            if (n_isv) nvs[n_head] <= n_scale;
            else       nks[n_head] <= n_scale;
        end
        if (ast == AIDLE) rq_addr <= region(layer, a_head);
        if (ast == ADDR && rd_valid && bi == '0) sc <= rd_data;
        if (!rst_n) begin
            ast     <= AIDLE;
            wbusy   <= 1'b0;
            written <= '0;
            for (int j = 0; j < HPC; j++) have[j] <= '0;
        end else begin
            if (l_start) begin
                written <= '0;
                for (int j = 0; j < HPC; j++) have[j] <= '0;
            end else if (n_valid) begin
                have[n_head][{n_isv, n_w}] <= 1'b1;
            end
            // writer
            if (!wbusy) begin
                for (int j = HPC - 1; j >= 0; j--)
                    if (!l_start && have[j] == 4'hF && !written[j]) begin
                        wbusy <= 1'b1;
                        wj    <= HJW'(j);
                        wk    <= '0;
                        wset  <= '0;
                    end
            end else if (wset != 2'd2) begin
                wset <= wset + 2'd1;
            end else if (wgo) begin
                if (wk == 3'd4) begin
                    wbusy       <= 1'b0;
                    written[wj] <= 1'b1;
                end else begin
                    wk <= wk + 3'd1;
                end
            end
            // reader
            case (ast)
                AIDLE: if (a_valid) begin
                    aj   <= a_head;
                    alen <= 16'((32'(pos) >> 4) * 65 + ((pos[3:0] != 4'd0) ? 1 + 4 * 32'(pos[3:0]) : 0));
                    acnt <= '0;
                    bi   <= '0;
                    nw   <= '0;
                    ast  <= (pos == '0) ? ANEW : AREQ;
                end
                AREQ: if (rq_ready) ast <= ADDR;
                ADDR: if (rd_valid && rd_ready) begin
                    bi   <= (bi == 7'd64) ? '0 : bi + 7'd1;
                    acnt <= acnt + 16'd1;
                    if (acnt == alen - 16'd1) ast <= ANEW;
                end
                ANEW: if (s_valid && s_ready) begin
                    nw <= nw + 2'd1;
                    if (nw == 2'd3) ast <= AIDLE;
                end
                default: ast <= AIDLE;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (l_start && (wbusy || wr_valid || ast != AIDLE)) $error("kv_cache: layer start while busy");
        if (n_valid && have[n_head][{n_isv, n_w}] && !l_start) $error("kv_cache: word written twice");
        if (a_valid && a_ready && 32'(pos) >= PMAX) $error("kv_cache: position beyond PMAX");
    end
endmodule
