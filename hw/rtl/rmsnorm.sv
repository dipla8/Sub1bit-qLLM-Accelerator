// L1 rmsnorm: y_i = bf16( x_i * w_i / sqrt(mean(x^2) + eps) ), bit-exact with layer_golden.rmsnorm.
// Used for the hidden-state norms (N = H: input_layernorm, post_attention_layernorm, the final norm) and, as a
// second instance with N = 128, for Qwen3's per-head q_norm / k_norm.
//
//   s_* : x and the norm weight w, PL bf16 each per beat, N/PL beats per vector
//   m_* : y, PL bf16 per beat
// Three passes over an on-chip copy of the vector (the sum must be complete before any output):
//   P1   store {x, w}, track Emax = the largest exponent among non-zero x
//   SUM  S = sum floor(M^2 * 2^(FRN - 2(Emax - E)))       (32 lanes per cycle: one adder tree + accumulator)
//   SCL  mean = S * KN * 2^(2 Emax - FRN - 32 - LGN), KN = round(2^(32+LGN) / N); + eps (aligned, floor);
//        normalized to a 32/33-bit m with an even exponent ev; r = isqrt(2^80 // m) bit-serially (25 cycles)
//   OUT  y_i = rnd_bf16(x_i * w_i * r * 2^(-40 - ev/2))   one rounding per output (PyTorch rounds twice)
// Latency (N = 2048, PL = 32): the first output beat follows the final input beat by NB + 34 cycles
// (NB = N/PL: SUM NB + 1, SCL 3, ISQRT 25, OUT 3); one vector at a time, the next P1 starts after the last OUT
// issue. Asserted by tb/rmsnorm.
module rmsnorm import bf16_pkg::*; #(
    parameter int N  = 2048,
    parameter int PL = 32
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               s_valid,
    output logic               s_ready,
    input  logic [PL*16-1:0]   s_x,
    input  logic [PL*16-1:0]   s_w,
    output logic               m_valid,
    input  logic               m_ready,
    output logic [PL*16-1:0]   m_y
);
    localparam int    NB    = N / PL;
    localparam int    BW    = $clog2(NB + 1);
    localparam int    IW    = (NB > 1) ? $clog2(NB) : 1;
    localparam int    LGN   = $clog2(N);
    localparam longint KN   = ((longint'(1) << (33 + LGN)) / longint'(N) + 1) / 2;
    localparam int    FRN   = 16;
    localparam int    RP    = 40;
    localparam int    EPS_M = 8796093;                 // float32(1e-6) = EPS_M * 2^EPS_E exactly
    localparam int    EPS_E = -43;
    localparam int    SBW   = 48;                      // S < N * 2^32
    localparam int    TMW   = SBW + 35;                // S * KN, KN <= 2^33
    localparam int    VW    = TMW + 1;
    localparam int    FD    = 4;
    localparam int    CW    = $clog2(FD + 1);

    initial assert (N % PL == 0 && N <= 16384) else $error("rmsnorm: N must be a multiple of PL and <= 16384");

    typedef enum logic [2:0] {P1, SUM, SC1, SC2, SC3, ISQ, OUT} st_t;
    st_t st;

    logic [32*PL-1:0]      mem [NB];
    logic [BW-1:0]         bi, ra;
    logic signed [XEW-1:0] emax;
    logic                  enz;                     // emax belongs to a non-zero element
    logic [SBW-1:0]        S, bsum;
    logic                  v1;
    logic [TMW-1:0]        tm;
    logic [VW-1:0]         v;
    logic signed [XEW-1:0] et, ev;
    logic [32:0]           mv;
    logic [24:0]           r;
    logic [4:0]            bitn;

    assign s_ready = st == P1;

    // ---------------------------------------------------------------- P1: beat maximum of the exponents
    logic                  bnz;
    logic signed [XEW-1:0] bmax;
    always_comb begin
        bnz  = 1'b0;
        bmax = '0;
        for (int i = 0; i < PL; i++)
            if (sig_ftz(s_x[i*16 +: 16]) != 8'd0 && (!bnz || expo(s_x[i*16 +: 16]) > bmax)) begin
                bnz  = 1'b1;
                bmax = expo(s_x[i*16 +: 16]);
            end
    end

    // ---------------------------------------------------------------- SUM: aligned squares of one stored beat
    logic [SBW-1:0] beat_sum;
    always_comb begin
        beat_sum = '0;
        for (int i = 0; i < PL; i++) begin
            logic [15:0] x;
            logic [7:0]  m;
            logic signed [XEW-1:0] d;
            x = mem[IW'(ra)][i*16 +: 16];
            m = sig_ftz(x);
            d = (emax - expo(x)) <<< 1;
            if (m != 8'd0 && d < XEW'(32))
                beat_sum = beat_sum + ((SBW'(16'(m) * 16'(m)) << FRN) >> 6'(d));
        end
    end

    // ---------------------------------------------------------------- SC2 / SC3 / ISQ helpers
    function automatic logic [6:0] bitlen_v(input logic [VW-1:0] x);
        logic [6:0] n = '0;
        for (int i = 0; i < VW; i++) if (x[i]) n = 7'(i + 1);
        return n;
    endfunction
    logic [24:0] rt;
    logic [83:0] rt2m;
    assign rt   = r | (25'd1 << bitn);

    logic [6:0]            vn;
    logic [32:0]           m0;
    logic signed [XEW-1:0] e0;
    always_comb begin
        vn = bitlen_v(v);
        if (vn > 7'd32) begin
            m0 = 33'(v >> (vn - 7'd32));
            e0 = ev + XEW'(vn) - XEW'(32);
        end else begin
            m0 = 33'(v << (7'd32 - vn));
            e0 = ev - (XEW'(32) - XEW'(vn));
        end
    end
    assign rt2m = 84'(50'(rt) * 50'(rt)) * 84'(mv);

    // ---------------------------------------------------------------- OUT: two stages -> FIFO
    logic                  o1v, o2v, fifo_rdy, issue;
    logic [32*PL-1:0]      o1w;
    logic [PL*16-1:0]      o2y;
    logic [CW-1:0]         fcnt, inflight;
    logic signed [XEW-1:0] ev2;
    assign ev2   = ev >>> 1;
    assign issue = st == OUT && (fcnt + inflight) < CW'(FD);

    for (genvar i = 0; i < PL; i++) begin : ln
        logic [15:0] x, w;
        assign x = o1w[i*16 +: 16];
        assign w = o1w[PL*16 + i*16 +: 16];
        always_ff @(posedge clk)
            o2y[i*16 +: 16] <= rnd_bf16(x[15] ^ w[15], MAGW'(41'(16'(sig_ftz(x)) * 16'(sig_ftz(w))) * 41'(r)),
                                        expo(x) + expo(w) - XEW'(RP) - ev2);
    end

    sync_fifo #(.W(PL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(o2v), .s_ready(fifo_rdy), .s_data(o2y),
        .m_valid, .m_ready, .m_data(m_y), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (s_valid && s_ready) mem[IW'(bi)] <= {s_w, s_x};
        if (issue) o1w <= mem[IW'(ra)];
        if (!rst_n) begin
            st       <= P1;
            bi       <= '0;
            ra       <= '0;
            v1       <= 1'b0;
            o1v      <= 1'b0;
            o2v      <= 1'b0;
            inflight <= '0;
        end else begin
            o1v      <= issue;
            o2v      <= o1v;
            inflight <= inflight + CW'(issue) - CW'(o2v);
            case (st)
                P1: if (s_valid) begin
                    if (bi == '0 || (bnz && (!enz || bmax > emax))) begin
                        emax <= bmax;
                        enz  <= (bi == '0) ? bnz : 1'b1;
                    end
                    if (bi == BW'(NB - 1)) begin
                        bi <= '0;
                        ra <= '0;
                        S  <= '0;
                        st <= SUM;
                    end else begin
                        bi <= bi + BW'(1);
                    end
                end
                SUM: begin
                    v1 <= ra != BW'(NB);
                    if (ra != BW'(NB)) begin
                        bsum <= beat_sum;
                        ra   <= ra + BW'(1);
                    end
                    if (v1) S <= S + bsum;
                    if (ra == BW'(NB) && !v1) st <= SC1;        // an all-zero x gives +0 whatever r is
                    if (ra == BW'(NB) && !v1) begin
                        r  <= '0;
                        ev <= '0;
                        ra <= '0;
                    end
                end
                SC1: begin
                    tm <= TMW'(S) * TMW'(KN);
                    et <= (emax <<< 1) - XEW'(FRN + 32 + LGN);
                    st <= SC2;
                end
                SC2: begin
                    if (et >= XEW'(EPS_E)) begin
                        v  <= VW'(tm) + ((et - XEW'(EPS_E) >= XEW'(32)) ? '0 : VW'(EPS_M) >> 6'(et - XEW'(EPS_E)));
                        ev <= et;
                    end else begin
                        v  <= ((XEW'(EPS_E) - et >= XEW'(TMW)) ? '0 : VW'(tm) >> 7'(XEW'(EPS_E) - et)) + VW'(EPS_M);
                        ev <= XEW'(EPS_E);
                    end
                    st <= SC3;
                end
                SC3: begin
                    mv   <= e0[0] ? m0 << 1 : m0;
                    ev   <= e0[0] ? e0 - XEW'(1) : e0;
                    r    <= '0;
                    bitn <= 5'd24;
                    st   <= ISQ;
                end
                ISQ: begin
                    if (rt2m <= (84'd1 << (2 * RP))) r <= rt;
                    if (bitn == 5'd0) begin
                        ra <= '0;
                        st <= OUT;
                    end else begin
                        bitn <= bitn - 5'd1;
                    end
                end
                OUT: if (issue) begin
                    if (ra == BW'(NB - 1)) begin
                        ra <= '0;
                        st <= P1;
                    end else begin
                        ra <= ra + BW'(1);
                    end
                end
                default: st <= P1;
            endcase
        end
    end

    always_ff @(posedge clk) if (o2v && !fifo_rdy) $error("rmsnorm: output FIFO overflow");
endmodule
