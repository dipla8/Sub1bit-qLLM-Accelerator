// L2 rope: rotary position embedding of one head (Qwen3 rotate_half pairing), bit-exact with layer_golden.rope.
//   out[i]      = x[i] * cos[i] - x[i+64] * sin[i]
//   out[i+64]   = x[i+64] * cos[i] + x[i] * sin[i]          i = 0 .. HD/2-1
// Both products are exact (8x8-bit significands) and their sum is rounded once (bf16_pkg sum_a .. rnd_c).
//   cs, sn : the token position's cos / sin rows (HD/2 bf16 each), held stable while its heads pass
//   s_*    : one head = HD/PL beats of PL bf16; s_byp (held on the head's beats) passes the head through unchanged
//            (the v heads, which have no rope, share the head pipeline)
//   m_*    : the rotated head, PL bf16 per beat
// A head is collected (HD/PL beats), then emitted at 1 beat per cycle. Latency: the first output beat is on m_*
// 12 cycles after the head's final input beat is accepted; II = 2 * HD/PL cycles per head. Asserted by tb/rope.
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
    localparam int FD  = 16;                    // covers the 10 cycles issue -> FIFO
    localparam int CW  = $clog2(FD + 1);

    initial assert (HD % PL == 0 && (HD / 2) % PL == 0) else $error("rope: HD/2 must be a multiple of PL");

    logic [HD*16-1:0] xh;
    logic             full, byp, fifo_rdy, issue;
    logic [9:0]       ov;                       // valid per stage: beat, operands, products, sum2 (7)
    logic [BW-1:0]    ib, ob, o1b;
    logic [PL*16-1:0] oy;
    logic [CW-1:0]    fcnt, inflight;

    assign s_ready = !full;
    assign issue   = full && (fcnt + inflight) < CW'(FD);

    for (genvar l = 0; l < PL; l++) begin : ln
        logic [15:0]           a, b, c, s, a2, b2, c2, s2, pac, pbs, yb;
        logic                  n2, sac, sbs;
        logic signed [XEW-1:0] eac, ebs;
        logic [7:0]            bp;                      // bypass and the bypassed value travel with the beat
        logic [15:0]           xp [2:8];
        sma_t                  qa;
        smb_t                  qb;
        smc_t                  qc;
        smd_t                  qd;
        rna_t                  qr;
        rnb_t                  qn;
        int                    i, j;
        always_comb begin
            i = 32'(o1b) * PL + l;
            j = (i < HD / 2) ? i : i - HD / 2;          // rotation pair
            a = xh[i*16 +: 16];
            b = xh[((i < HD / 2) ? i + HD / 2 : j)*16 +: 16];
            c = cs[j*16 +: 16];
            s = sn[j*16 +: 16];
        end
        always_ff @(posedge clk) begin
            {a2, b2, c2, s2} <= {a, b, c, s};
            n2  <= i < HD / 2;                          // x cos - x' sin in the lower half
            sac <= a2[15] ^ c2[15];
            pac <= 16'(sig_ftz(a2)) * 16'(sig_ftz(c2));
            eac <= expo(a2) + expo(c2);
            sbs <= b2[15] ^ s2[15] ^ n2;
            pbs <= 16'(sig_ftz(b2)) * 16'(sig_ftz(s2));
            ebs <= expo(b2) + expo(s2);
            qa  <= sum_a(sac, pac, eac, sbs, pbs, ebs);
            qb  <= sum_b(qa);
            qc  <= sum_c(qb);
            qd  <= sum_d(qc);
            qr  <= sum_r(qd);
            qn  <= rnd_b(qr);
            yb  <= rnd_c(qn);
            bp    <= {bp[6:0], byp};
            xp[2] <= a2;
            xp[3] <= xp[2];
            xp[4] <= xp[3];
            xp[5] <= xp[4];
            xp[6] <= xp[5];
            xp[7] <= xp[6];
            xp[8] <= xp[7];
        end
        // the last register's select
        logic        bpo;
        logic [15:0] xo;
        always_ff @(posedge clk) begin
            bpo <= bp[7];
            xo  <= xp[8];
        end
        assign oy[l*16 +: 16] = bpo ? xo : yb;
    end

    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(ov[9]), .s_ready(fifo_rdy), .s_data(oy),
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
            ov       <= '0;
            inflight <= '0;
        end else begin
            ov       <= {ov[8:0], issue};
            inflight <= inflight + CW'(issue) - CW'(ov[9]);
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

    always_ff @(posedge clk) if (ov[9] && !fifo_rdy) $error("rope: output FIFO overflow");
endmodule
