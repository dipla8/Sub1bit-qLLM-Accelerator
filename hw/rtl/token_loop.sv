// O4 token_loop: the persistent token-generation loop (FINAL PLAN step 4): prompt ids in, generated ids out, no host
// work per token. It only sequences the engines; activations, KV cache and weights never pass through it.
//
//   start (pulse) latches plen (>= 1 prompt tokens), max_new (>= 1 tokens to generate), eos; busy until the last
//   generated id has been taken from o_*.
//   Per token at position pos:  embedding row (O3) -> layers 0 .. NL-1 (l_*: start with l_idx, l_pos; l_done pulse)
//                               -> lm_head (h_*: final norm + V4, start with h_pos; the chosen id returns on hr_*)
//   Prompt tokens:   the ids go straight from p_* to the embedding fetcher (f_*), which reads ahead (its row FIFO),
//                    and the lm_head is skipped for all but the last prompt token: its output would be discarded.
//   Generated tokens: hr_id goes out on o_* and, unless it is eos, the max_new-th token or position PMAX-1, back
//                    into the fetcher as the next input (o_last marks the final id).
//   Layer 0 is started together with the fetch: it reads its input row from the fetcher as it arrives.
//
// Controller overhead (asserted by tb/token_ctrl): 1 idle cycle between consecutive engine runs, so NL + 1 cycles
// per generated token and NL cycles per prompt token, for any engine timing (~1e6 cycles per token on the U250).
module token_loop #(
    parameter int NL   = 28,
    parameter int IDW  = 18,
    parameter int PW   = 16,
    parameter int NGW  = 16,
    parameter int PMAX = 32768
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     start,
    input  logic [PW-1:0]            plen,
    input  logic [NGW-1:0]           max_new,
    input  logic [IDW-1:0]           eos,
    output logic                     busy,
    input  logic                     p_valid,
    output logic                     p_ready,
    input  logic [IDW-1:0]           p_id,
    output logic                     f_valid,
    input  logic                     f_ready,
    output logic [IDW-1:0]           f_id,
    output logic                     l_valid,
    input  logic                     l_ready,
    output logic [((NL > 1) ? $clog2(NL) : 1)-1:0] l_idx,
    output logic [PW-1:0]            l_pos,
    input  logic                     l_done,
    output logic                     h_valid,
    input  logic                     h_ready,
    output logic [PW-1:0]            h_pos,
    input  logic                     hr_valid,
    output logic                     hr_ready,
    input  logic [IDW-1:0]           hr_id,
    output logic                     o_valid,
    input  logic                     o_ready,
    output logic [IDW-1:0]           o_id,
    output logic                     o_last
);
    localparam int LIW = (NL > 1) ? $clog2(NL) : 1;
    typedef enum logic [2:0] {IDLE, LGO, LWAIT, HGO, HWAIT, FIN} st_t;

    st_t            st;
    logic [PW-1:0]  pos, np_left, plen_r;
    logic [NGW-1:0] gen, maxn_r;
    logic [IDW-1:0] eos_r, fb_id;
    logic           fb_valid, stop;

    // fetch source: the prompt while prompt ids remain, then the generated ids
    assign f_valid = (np_left != '0) ? p_valid : fb_valid;
    assign f_id    = (np_left != '0) ? p_id : fb_id;
    assign p_ready = (np_left != '0) && f_ready;

    assign busy     = st != IDLE;
    assign l_valid  = st == LGO;
    assign l_pos    = pos;
    assign h_valid  = st == HGO;
    assign h_pos    = pos;
    assign hr_ready = st == HWAIT && !o_valid;
    assign stop     = hr_id == eos_r || gen + NGW'(1) == maxn_r || 32'(pos) + 1 == PMAX - 1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st       <= IDLE;
            pos      <= '0;
            np_left  <= '0;
            gen      <= '0;
            l_idx    <= '0;
            fb_valid <= 1'b0;
            o_valid  <= 1'b0;
            o_last   <= 1'b0;
        end else begin
            if (f_valid && f_ready) begin
                if (np_left != '0) np_left <= np_left - PW'(1);
                else               fb_valid <= 1'b0;
            end
            if (o_valid && o_ready) o_valid <= 1'b0;
            case (st)
                IDLE: if (start) begin
                    plen_r  <= plen;
                    maxn_r  <= max_new;
                    eos_r   <= eos;
                    np_left <= plen;
                    pos     <= '0;
                    gen     <= '0;
                    l_idx   <= '0;
                    st      <= LGO;
                end
                LGO: if (l_ready) st <= LWAIT;
                LWAIT: if (l_done) begin
                    if (l_idx != LIW'(NL - 1)) begin
                        l_idx <= l_idx + LIW'(1);
                        st    <= LGO;
                    end else if (pos + PW'(1) < plen_r) begin      // a prompt token: no lm_head
                        l_idx <= '0;
                        pos   <= pos + PW'(1);
                        st    <= LGO;
                    end else begin
                        st <= HGO;
                    end
                end
                HGO: if (h_ready) st <= HWAIT;
                HWAIT: if (hr_valid && hr_ready) begin
                    o_valid <= 1'b1;
                    o_id    <= hr_id;
                    o_last  <= stop;
                    gen     <= gen + NGW'(1);
                    if (stop) begin
                        st <= FIN;
                    end else begin
                        fb_valid <= 1'b1;
                        fb_id    <= hr_id;
                        l_idx    <= '0;
                        pos      <= pos + PW'(1);
                        st       <= LGO;
                    end
                end
                FIN: if (!o_valid || o_ready) st <= IDLE;
                default: st <= IDLE;
            endcase
        end
    end
endmodule
