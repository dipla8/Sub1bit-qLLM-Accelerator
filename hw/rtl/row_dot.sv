// row_dot: integer GEMV row engine for the V4 lm_head (O1 first pass with WW = 4, O2 rescore with WW = 8).
//
//   P_r = sum_i w_ri * q_i      exact; rows of H signed WW-bit weights, H signed XW-bit activation lanes
//
// A row arrives as NWR = H / WL consecutive 512-bit words, WL = 512 / WW weights per word (element i of the word in
// bits WW*i .. WW*i+WW-1, two's complement). The activations sit in an x buffer written PL lanes at a time
// (xw_*: segment xw_addr = lanes PL*xw_addr ..); the caller must not write it while rows of the same vector stream.
// s_side is any per-row tag (row index, scale), sampled with the row's final word and returned with P on m_*.
// Pipeline: word + x select (1) | WL multipliers (1) | adder tree (log2 WL) | row accumulator -> FIFO.
//
// Latency: P is on m_* 3 + log2(WL) cycles after the row's final word is accepted (10 for int4, 9 for int8).
// II = 1 word per cycle; s_ready only drops when FIFO_DEPTH rows are waiting (in the FIFO + in flight).
module row_dot #(
    parameter int H          = 2048,
    parameter int WW         = 4,
    parameter int XW         = 16,
    parameter int PL         = 32,
    parameter int ACCW       = 32,
    parameter int SBW        = 8,
    parameter int FIFO_DEPTH = 16
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         xw_en,
    input  logic [$clog2(H/PL)-1:0]      xw_addr,
    input  logic [PL*XW-1:0]             xw_data,
    input  logic                         s_valid,
    output logic                         s_ready,
    input  logic [511:0]                 s_data,
    input  logic [SBW-1:0]               s_side,
    output logic                         m_valid,
    input  logic                         m_ready,
    output logic signed [ACCW-1:0]       m_p,
    output logic [SBW-1:0]               m_side
);
    localparam int WL   = 512 / WW;
    localparam int NWR  = H / WL;
    localparam int SPW  = WL / PL;
    localparam int NB   = H / PL;
    localparam int XBW  = $clog2(NB);
    localparam int PW   = WW + XW;
    localparam int LG   = $clog2(WL);
    localparam int TW   = PW + LG;
    localparam int DL   = LG + 2;             // delay line: accept -> tree output
    localparam int CW   = $clog2(FIFO_DEPTH + 1);
    localparam int WRW  = (NWR > 1) ? $clog2(NWR) : 1;

    initial assert (H % WL == 0 && WL % PL == 0) else $error("row_dot: H must be a multiple of 512/WW");

    logic [PL*XW-1:0] xseg [NB];
    always_ff @(posedge clk) if (xw_en) xseg[xw_addr] <= xw_data;

    logic           accept, lastw;
    logic [WRW-1:0] w;
    assign accept = s_valid && s_ready;
    assign lastw  = (w == WRW'(NWR - 1));

    // stage 1: weights and the matching x word
    logic [511:0]       wd1;
    logic [WL*XW-1:0]   xd1;
    always_ff @(posedge clk) begin
        wd1 <= s_data;
        for (int s = 0; s < SPW; s++) xd1[s*PL*XW +: PL*XW] <= xseg[XBW'(32'(w) * SPW + s)];
    end

    // stage 2: products
    logic [WL*PW-1:0] prod;
    for (genvar l = 0; l < WL; l++) begin : mul
        logic signed [PW-1:0] a, b;
        assign a = PW'($signed(wd1[l*WW +: WW]));
        assign b = PW'($signed(xd1[l*XW +: XW]));
        always_ff @(posedge clk) prod[l*PW +: PW] <= a * b;
    end

    logic signed [TW-1:0] tot;
    addtree_pipe #(.N(WL), .W(PW)) u_tree (.clk(clk), .in(prod), .out(tot));

    // flags and side tag travel alongside
    logic [DL-1:0]  vpipe, lpipe;
    logic [SBW-1:0] spipe [DL];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vpipe <= '0;
            lpipe <= '0;
        end else begin
            vpipe <= {vpipe[DL-2:0], accept};
            lpipe <= {lpipe[DL-2:0], accept && lastw};
        end
        spipe[0] <= s_side;
        for (int i = 1; i < DL; i++) spipe[i] <= spipe[i-1];
    end

    // row accumulator
    logic                   first;
    logic signed [ACCW-1:0] acc, acc_next;
    assign acc_next = (first ? '0 : acc) + ACCW'(tot);
    always_ff @(posedge clk) begin
        if (!rst_n)              first <= 1'b1;
        else if (vpipe[DL-1])    first <= lpipe[DL-1];
        if (vpipe[DL-1]) acc <= acc_next;
    end

    // word counter
    always_ff @(posedge clk)
        if (!rst_n)      w <= '0;
        else if (accept) w <= lastw ? '0 : w + WRW'(1);

    // output FIFO + credit
    logic          fifo_wr, fifo_rdy;
    logic [CW-1:0] fifo_cnt, inflight;
    assign fifo_wr = vpipe[DL-1] && lpipe[DL-1];
    sync_fifo #(.W(ACCW + SBW), .DEPTH(FIFO_DEPTH)) u_fifo (
        .clk, .rst_n,
        .s_valid(fifo_wr), .s_ready(fifo_rdy), .s_data({acc_next, spipe[DL-1]}),
        .m_valid, .m_ready, .m_data({m_p, m_side}), .count(fifo_cnt)
    );
    always_ff @(posedge clk) begin
        if (!rst_n) inflight <= '0;
        else        inflight <= inflight + CW'(accept && lastw) - CW'(fifo_wr);
        if (rst_n && fifo_wr && !fifo_rdy) $error("row_dot: FIFO overflow");
    end
    assign s_ready = (fifo_cnt + inflight) < CW'(FIFO_DEPTH);
endmodule
