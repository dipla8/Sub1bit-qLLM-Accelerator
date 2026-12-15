// L2 rope: rotary position embedding of one head (Qwen3 rotate_half pairing), bit-exact with layer_golden.rope.
//   out[i]      = x[i] * cos[i] - x[i+64] * sin[i]
//   out[i+64]   = x[i+64] * cos[i] + x[i] * sin[i]          i = 0 .. HD/2-1
// Both products are exact (8x8-bit significands) and their sum is rounded once (bf16_pkg::sum2).
//   cs, sn : the token position's cos / sin rows (HD/2 bf16 each), held stable while its heads pass
//   s_*    : one head = HD/PL beats of PL bf16; s_byp (held on the head's beats) passes the head through unchanged
//            (the v heads, which have no rope, share the head pipeline)
//   m_*    : the rotated head, PL bf16 per beat
// A head is collected (HD/PL beats), then emitted at 1 beat per cycle. Latency: the first output beat is on m_*
// 4 cycles after the head's final input beat is accepted; II = 2 * HD/PL cycles per head. Asserted by tb/rope.
module rope import bf16_pkg::*; #(
    parameter int HD = 128,
    parameter int PL = 32
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic [HD/2*16-1:0]   cs,
    input  logic [HD/2*16-1:0]   sn,
    input  logic                 s_valid,
    output logic                 s_ready,
    input  logic [PL*16-1:0]     s_x,
    input  logic                 s_byp,
    output logic                 m_valid,
    input  logic                 m_ready,
    output logic [PL*16-1:0]     m_y
);
    localparam int NBH = HD / PL;
    localparam int BW  = (NBH > 1) ? $clog2(NBH) : 1;
    localparam int FD  = 4;
    localparam int CW  = $clog2(FD + 1);

    initial assert (HD % PL == 0 && (HD / 2) % PL == 0) else $error("rope: HD/2 must be a multiple of PL");

    logic [HD*16-1:0] xh;
    logic             full, byp, o1v, o2v, fifo_rdy, issue;
    logic [BW-1:0]    ib, ob, o1b;
    logic [PL*16-1:0] o2y;
    logic [CW-1:0]    fcnt, inflight;

    assign s_ready = !full;
    assign issue   = full && (fcnt + inflight) < CW'(FD);

    for (genvar l = 0; l < PL; l++) begin : ln
        logic [15:0] a, b, c, s, y;
        int          i;
        always_comb begin
            i = 32'(o1b) * PL + l;
            a = xh[i*16 +: 16];
            if (i < HD / 2) begin
                b = xh[(i + HD/2)*16 +: 16];
                c = cs[i*16 +: 16];
                s = sn[i*16 +: 16];
                y = sum2(a[15] ^ c[15], 16'(sig_ftz(a)) * 16'(sig_ftz(c)), expo(a) + expo(c),
                         b[15] ^ s[15] ^ 1'b1, 16'(sig_ftz(b)) * 16'(sig_ftz(s)), expo(b) + expo(s));
            end else begin
                b = xh[(i - HD/2)*16 +: 16];
                c = cs[(i - HD/2)*16 +: 16];
                s = sn[(i - HD/2)*16 +: 16];
                y = sum2(a[15] ^ c[15], 16'(sig_ftz(a)) * 16'(sig_ftz(c)), expo(a) + expo(c),
                         b[15] ^ s[15], 16'(sig_ftz(b)) * 16'(sig_ftz(s)), expo(b) + expo(s));
            end
        end
        always_ff @(posedge clk) o2y[l*16 +: 16] <= byp ? a : y;
    end

    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(o2v), .s_ready(fifo_rdy), .s_data(o2y),
        .m_valid, .m_ready, .m_data(m_y), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (s_valid && s_ready) begin
            xh[32'(ib) * PL * 16 +: PL * 16] <= s_x;
            if (ib == '0) byp <= s_byp;
        end
        if (issue) o1b <= ob;
        if (!rst_n) begin
            full     <= 1'b0;
            ib       <= '0;
            ob       <= '0;
            o1v      <= 1'b0;
            o2v      <= 1'b0;
            inflight <= '0;
        end else begin
            o1v      <= issue;
            o2v      <= o1v;
            inflight <= inflight + CW'(issue) - CW'(o2v);
            if (s_valid && s_ready) begin
                ib <= (ib == BW'(NBH - 1)) ? '0 : ib + BW'(1);
                if (ib == BW'(NBH - 1)) full <= 1'b1;
            end
            if (issue) begin
                ob <= (ob == BW'(NBH - 1)) ? '0 : ob + BW'(1);
                if (ob == BW'(NBH - 1)) full <= 1'b0;
            end
        end
    end

    always_ff @(posedge clk) if (o2v && !fifo_rdy) $error("rope: output FIFO overflow");
endmodule
