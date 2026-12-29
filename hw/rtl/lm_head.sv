// O2 lm_head: the V4 lm_head over NCH DDR channels. Vocabulary row r lives on channel r % NCH, so every channel scans
// NV / NCH rows at its own DDR rate and the first pass takes 1 / NCH of the time.
//
//   x_* : h (the final-norm hidden state, bf16), PL per beat -> stage a (in_quant, F16, s_pre = 1), once for all
//         channels -> the x buffers of every v4_lmhead (a beat moves when all of them can take it)
//   p_*, c_*, r_* : per channel, as in v4_lmhead (int4 rows in, K candidate ids out, their int8 rows in)
//   m_* : the token id: the best of the NCH channel winners by exact value (exact_max), ties -> lower id
// Each channel keeps its own K best rows, so together they cover at least the K best rows of the whole vocabulary
// (golden: lmhead_golden.v4_token_nch). Timing: the slowest channel, plus 4 cycles per channel for the final choice.
module lm_head #(
    parameter int H   = 2048,
    parameter int NV  = 1024,
    parameter int NCH = 4,
    parameter int K   = 64,
    parameter int PL  = 32,
    parameter int IW  = 18,
    parameter int EW  = 12
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                x_valid,
    output logic                x_ready,
    input  logic [PL*16-1:0]    x_h,
    input  logic [NCH-1:0]      p_valid,
    output logic [NCH-1:0]      p_ready,
    input  logic [NCH*512-1:0]  p_data,
    input  logic [NCH*8-1:0]    p_a,
    output logic [NCH-1:0]      c_valid,
    input  logic [NCH-1:0]      c_ready,
    output logic [NCH*IW-1:0]   c_idx,
    input  logic [NCH-1:0]      r_valid,
    output logic [NCH-1:0]      r_ready,
    input  logic [NCH*512-1:0]  r_data,
    input  logic [NCH*16-1:0]   r_scale,
    input  logic [NCH*IW-1:0]   r_idx,
    output logic                m_valid,
    input  logic                m_ready,
    output logic [IW-1:0]       m_idx
);
    localparam int PMW = 44;                       // v4_lmhead's m_pm
    localparam int CW  = (NCH > 1) ? $clog2(NCH) : 1;

    // ---------------------------------------------------------------- stage a, broadcast
    logic             qv, ql, unused_sh;
    logic [PL*16-1:0] qq;
    logic [EW-1:0]    unused_ez;
    logic [NCH-1:0]   q_rdy;
    in_quant #(.IN(H), .PL(PL), .XW(16), .GROUP(0), .DZ(0), .SHW(1), .EW(EW)) u_a (
        .clk, .rst_n, .s_valid(x_valid), .s_ready(x_ready), .s_x(x_h), .s_sp({PL{16'h3F80}}), .s_nb(16'(H / PL)),
        .m_valid(qv), .m_ready(&q_rdy), .m_q(qq), .m_sh(unused_sh), .m_ez(unused_ez), .m_last(ql)
    );

    // ---------------------------------------------------------------- one V4 unit per channel
    logic [NCH-1:0]        w_v, w_r, unused_cl;
    logic signed [PMW-1:0] w_pm [NCH];
    logic signed [EW-1:0]  w_e  [NCH];
    logic [IW-1:0]         w_i  [NCH];
    logic [CW-1:0]         sel;                    // the channel whose winner is compared next
    logic                  mx_rdy;
    for (genvar c = 0; c < NCH; c++) begin : ch
        v4_lmhead #(.H(H), .NV((NV + NCH - 1 - c) / NCH), .V0(c), .STEP(NCH), .K(K), .PL(PL), .IW(IW), .EW(EW)) u_v4 (
            .clk, .rst_n, .q_valid(qv && (&q_rdy)), .q_ready(q_rdy[c]), .q_data(qq), .q_last(ql),
            .p_valid(p_valid[c]), .p_ready(p_ready[c]), .p_data(p_data[c*512 +: 512]), .p_a(p_a[c*8 +: 8]),
            .c_valid(c_valid[c]), .c_ready(c_ready[c]), .c_idx(c_idx[c*IW +: IW]), .c_last(unused_cl[c]),
            .r_valid(r_valid[c]), .r_ready(r_ready[c]), .r_data(r_data[c*512 +: 512]), .r_scale(r_scale[c*16 +: 16]),
            .r_idx(r_idx[c*IW +: IW]),
            .m_valid(w_v[c]), .m_ready(w_r[c]), .m_idx(w_i[c]), .m_pm(w_pm[c]), .m_e(w_e[c])
        );
        assign w_r[c] = mx_rdy && sel == CW'(c);
    end

    // ---------------------------------------------------------------- best of the channel winners, in channel order
    logic signed [PMW-1:0] unused_pm;
    logic signed [EW-1:0]  unused_e;
    always_ff @(posedge clk)
        if (!rst_n)                    sel <= '0;
        else if (w_v[sel] && mx_rdy)   sel <= (sel == CW'(NCH - 1)) ? '0 : sel + CW'(1);
    exact_max #(.PMW(PMW), .EW(EW), .IW(IW)) u_best (
        .clk, .rst_n, .s_valid(w_v[sel]), .s_ready(mx_rdy), .s_pm(w_pm[sel]), .s_e(w_e[sel]), .s_idx(w_i[sel]),
        .s_last(sel == CW'(NCH - 1)), .m_valid, .m_ready, .m_pm(unused_pm), .m_e(unused_e), .m_idx
    );
    wire unused_ok = &{1'b0, unused_sh, unused_ez, unused_cl, unused_pm, unused_e};
endmodule
