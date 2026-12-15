// O1 stream_topk: streaming top-K (K = 1 is streaming argmax). FINAL PLAN step 2 "streaming argmax / top-k".
//
// Keeps the K best (score, idx) pairs seen so far in a sorted register list: best first, ordered by score
// descending and, on equal scores, idx ascending (the same order as lmhead_golden.topk / np.lexsort). Each input
// is compared with all K entries in parallel (K comparators) and inserted in one cycle, shifting the worse
// entries down by one: no sorting pass, no stored scores, II = 1 input per cycle.
// s_last marks the final input of a set; the K entries are then read out best first on m_* (m_last on the K-th),
// s_ready stays low during the read-out, and the list is emptied for the next set. m_ok = 0 marks entries that
// were never filled (fewer than K inputs in the set).
// Merging slices: feed the K-lists of several slices (any order) through another stream_topk instance.
//
// Latency: the best entry is on m_* 1 cycle after s_last is accepted; read-out takes K cycles with m_ready high.
module stream_topk #(
    parameter int K  = 64,
    parameter int SW = 38,
    parameter int IW = 18
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  s_valid,
    output logic                  s_ready,
    input  logic signed [SW-1:0]  s_score,
    input  logic [IW-1:0]         s_idx,
    input  logic                  s_last,
    output logic                  m_valid,
    input  logic                  m_ready,
    output logic signed [SW-1:0]  m_score,
    output logic [IW-1:0]         m_idx,
    output logic                  m_ok,
    output logic                  m_last
);
    localparam int KW = (K > 1) ? $clog2(K) : 1;

    logic signed [SW-1:0] sc [K];
    logic [IW-1:0]        ix [K];
    logic                 ok [K];
    logic [K-1:0]         bt;              // the new input beats entry i (monotone: 0..0 1..1)
    logic                 accept, rd_active, clear;
    logic [KW-1:0]        rd;

    assign accept  = s_valid && s_ready;
    assign s_ready = !rd_active;

    always_comb
        for (int i = 0; i < K; i++)
            bt[i] = !ok[i] || (s_score > sc[i]) || (s_score == sc[i] && s_idx < ix[i]);

    for (genvar i = 0; i < K; i++) begin : ent
        always_ff @(posedge clk) begin
            if (!rst_n || clear) begin
                ok[i] <= 1'b0;
            end else if (accept && bt[i]) begin
                if (i == 0) begin
                    sc[i] <= s_score;
                    ix[i] <= s_idx;
                    ok[i] <= 1'b1;
                end else if (!bt[(i > 0) ? i - 1 : 0]) begin   // first entry the input beats: it goes here
                    sc[i] <= s_score;
                    ix[i] <= s_idx;
                    ok[i] <= 1'b1;
                end else begin                                  // shift down
                    sc[i] <= sc[(i > 0) ? i - 1 : 0];
                    ix[i] <= ix[(i > 0) ? i - 1 : 0];
                    ok[i] <= ok[(i > 0) ? i - 1 : 0];
                end
            end
        end
    end

    assign clear = rd_active && m_ready && (rd == KW'(K - 1));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_active <= 1'b0;
            rd        <= '0;
        end else if (accept && s_last) begin
            rd_active <= 1'b1;
            rd        <= '0;
        end else if (rd_active && m_ready) begin
            if (rd == KW'(K - 1)) rd_active <= 1'b0;
            else                  rd <= rd + KW'(1);
        end
    end

    assign m_valid = rd_active;
    assign m_score = sc[rd];
    assign m_idx   = ix[rd];
    assign m_ok    = ok[rd];
    assign m_last  = rd == KW'(K - 1);
endmodule
