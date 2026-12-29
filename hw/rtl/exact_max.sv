// O2 exact_max: streaming argmax over exact values pm * 2^e, ties -> lower index. The two operands are aligned to a
// common exponent (2 * PMW bits wide, shift capped at PMW - 1), so nothing is rounded. Used by v4_lmhead (its K
// rescored rows) and by lm_head (the winners of its channels).
//   s_* : the values of one set, s_last on the final one. One value every 4 cycles: the compare takes 3 cycles and
//         its result feeds the next one.
//   m_* : the winner; the next set starts after it is taken.
module exact_max #(
    parameter int PMW = 44,
    parameter int EW  = 12,
    parameter int IW  = 18
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  s_valid,
    output logic                  s_ready,
    input  logic signed [PMW-1:0] s_pm,
    input  logic signed [EW-1:0]  s_e,
    input  logic [IW-1:0]         s_idx,
    input  logic                  s_last,
    output logic                  m_valid,
    input  logic                  m_ready,
    output logic signed [PMW-1:0] m_pm,
    output logic signed [EW-1:0]  m_e,
    output logic [IW-1:0]         m_idx
);
    localparam int CMPW = 2 * PMW;                // aligned compare width

    logic                   xv, xl, c2v, c3v, bvalid, win;
    logic signed [PMW-1:0]  xpm;
    logic signed [EW-1:0]   xe, de;
    logic [IW-1:0]          xi;
    logic signed [CMPW-1:0] ca, cb, ca3, cb3;

    assign s_ready = !m_valid && !xv && !c2v && !c3v;
    always_ff @(posedge clk) begin
        if (!rst_n) xv <= 1'b0;
        else        xv <= s_valid && s_ready;
        if (s_valid && s_ready) begin
            xpm <= s_pm;
            xe  <= s_e;
            xi  <= s_idx;
            xl  <= s_last;
        end
    end

    always_comb begin
        ca = CMPW'(xpm);
        cb = CMPW'(m_pm);
        if (de >= 0) ca = ca <<< ((de > EW'(PMW - 1)) ? (PMW - 1) : 32'(de));
        else         cb = cb <<< ((-de > EW'(PMW - 1)) ? (PMW - 1) : -32'(de));
        win = !bvalid || ca3 > cb3 || (ca3 == cb3 && xi < m_idx);
    end
    always_ff @(posedge clk) begin                 // xv: exponent difference; c2v: align; c3v: compare and update
        de  <= xe - m_e;
        ca3 <= ca;
        cb3 <= cb;
        if (!rst_n) {c2v, c3v} <= '0;
        else        {c2v, c3v} <= {xv, c2v};
    end

    always_ff @(posedge clk) begin                 // the best so far sits in m_pm / m_e / m_idx
        if (!rst_n) begin
            bvalid  <= 1'b0;
            m_valid <= 1'b0;
        end else begin
            if (c3v) begin
                if (win) begin
                    m_pm  <= xpm;
                    m_e   <= xe;
                    m_idx <= xi;
                end
                bvalid <= !xl;
                if (xl) m_valid <= 1'b1;
            end
            if (m_valid && m_ready) m_valid <= 1'b0;
        end
    end
endmodule
