// U3 x_feed: stage a once for all slices. Every slice needs the same quantized x, so one in_quant feeds NS of them.
//   x_* : the input vector, PL bf16 elements of x and of s_pre per beat, and its linear's shape (held on all beats)
//   q_* : one port per slice: beats of PL lanes (q_q), their group shift (q_sh), the shape, and with q_last the vector's e_z
// The slices sit on different dies, so a beat goes to each through XL registers into a FIFO next to it, and the freed
// places come back through XL registers as credits. The slices need not be in step.
module x_feed #(
    parameter int NS    = 4,
    parameter int IN    = 6144,
    parameter int LANES = 512,
    parameter int PL    = 32,
    parameter int XW    = 16,
    parameter int GROUP = 0,
    parameter int DZ    = 0,
    parameter int SHW   = 1,
    parameter int EW    = 12,
    parameter int XWW   = 4,            // shape fields: wxl = IN/LANES - 1 and the rest (CW bits, passed through)
    parameter int CW    = 13,
    parameter int XL    = 3
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   x_valid,
    output logic                   x_ready,
    input  logic [PL*16-1:0]       x_x,
    input  logic [PL*16-1:0]       x_sp,
    input  logic [XWW-1:0]         x_wxl,
    input  logic [CW-1:0]          x_cfg,
    output logic [NS-1:0]          q_valid,
    input  logic [NS-1:0]          q_ready,
    output logic [NS*PL*XW-1:0]    q_q,
    output logic [NS*SHW-1:0]      q_sh,
    output logic [NS-1:0]          q_last,
    output logic [NS*EW-1:0]       q_ez,
    output logic [NS*(XWW+CW)-1:0] q_cfg
);
    localparam int SPW = LANES / PL;                // beats per x word
    localparam int BW  = $clog2(IN / PL + 1);
    localparam int W   = PL * XW + SHW + 1 + EW + XWW + CW;
    localparam int FD  = 16;                        // covers the credit loop, 2 XL + 2 cycles
    localparam int UW  = $clog2(FD + 1);

    initial assert (FD >= 2 * XL + 2) else $error("x_feed: FIFO shorter than the credit loop");

    logic                 qv, qr, ql;
    logic [PL*XW-1:0]     qq;
    logic [SHW-1:0]       qs;
    logic signed [EW-1:0] qe;
    logic [BW-1:0]        xb, xnb;                  // x beat counter, beats in this vector
    logic                 cf_push, cf_rdy, cf_v;
    logic [XWW+CW-1:0]    cf;
    logic [2:0]           cf_cnt;
    assign xnb     = BW'((32'(x_wxl) + 1) * SPW);
    assign cf_push = x_valid && x_ready && xb == '0;
    always_ff @(posedge clk)
        if (!rst_n) xb <= '0;
        else if (x_valid && x_ready) xb <= (xb == xnb - BW'(1)) ? '0 : xb + BW'(1);

    sync_fifo #(.W(XWW + CW), .DEPTH(4)) u_cfg (
        .clk, .rst_n, .s_valid(cf_push), .s_ready(cf_rdy), .s_data({x_wxl, x_cfg}),
        .m_valid(cf_v), .m_ready(qv && qr && ql), .m_data(cf), .count(cf_cnt)
    );
    in_quant #(.IN(IN), .PL(PL), .XW(XW), .GROUP(GROUP), .DZ(DZ), .SHW(SHW), .EW(EW)) u_a (
        .clk, .rst_n, .s_valid(x_valid), .s_ready(x_ready), .s_x(x_x), .s_sp(x_sp), .s_nb(16'(xnb)),
        .m_valid(qv), .m_ready(qr), .m_q(qq), .m_sh(qs), .m_ez(qe), .m_last(ql)
    );

    logic [NS-1:0] room;
    logic          issue;
    assign qr    = &room;
    assign issue = qv && qr;
    for (genvar s = 0; s < NS; s++) begin : sl
        logic [UW-1:0] used, unused_cnt;            // beats sent and not yet known to be taken
        // real registers, one chain per slice (they hold the same x, so synthesis would merge them): they cross the dies
        (* shreg_extract = "no", keep = "true" *) logic [XL-1:0] bv, cr;
        (* shreg_extract = "no", keep = "true" *) logic [W-1:0]  bd [XL];
        logic          rdy;
        assign room[s] = used != UW'(FD);
        always_ff @(posedge clk) begin
            bd[0] <= {cf, qe, ql, qs, qq};
            for (int i = 1; i < XL; i++) bd[i] <= bd[i-1];
            if (!rst_n) begin
                bv   <= '0;
                cr   <= '0;
                used <= '0;
            end else begin
                bv   <= {bv[XL-2:0], issue};
                cr   <= {cr[XL-2:0], q_valid[s] && q_ready[s]};
                used <= used + UW'(issue) - UW'(cr[XL-1]);
            end
            if (rst_n && bv[XL-1] && !rdy) $error("x_feed: slice FIFO overflow");
        end
        sync_fifo #(.W(W), .DEPTH(FD)) u_f (
            .clk, .rst_n, .s_valid(bv[XL-1]), .s_ready(rdy), .s_data(bd[XL-1]), .m_valid(q_valid[s]), .m_ready(q_ready[s]),
            .m_data({q_cfg[s*(XWW+CW) +: XWW+CW], q_ez[s*EW +: EW], q_last[s], q_sh[s*SHW +: SHW], q_q[s*PL*XW +: PL*XW]}),
            .count(unused_cnt)
        );
        wire unused_ok = &{1'b0, unused_cnt};
    end

    always_ff @(posedge clk) begin
        if (rst_n && cf_push && !cf_rdy) $error("x_feed: shape FIFO overflow");
        if (rst_n && issue && ql && !cf_v) $error("x_feed: x vector without its shape");
        if (rst_n && cf_push && 32'(xnb) > IN / PL) $error("x_feed: vector longer than IN");
    end
    wire unused_ok = &{1'b0, cf_cnt};
endmodule
