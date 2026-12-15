// O5 rope_fetch: the RoPE row of a position from DDR (the table is precomputed: PMAX rows x 4 words at BASE,
// row p = [cos 0-31][cos 32-63][sin 0-31][sin 32-63], bf16, golden layer_golden.rope_row). One request at a time;
// cs / sn are held until the next request completes (`done` pulses), as decoder_layer needs them for a whole layer.
module rope_fetch #(
    parameter int AW   = 20,
    parameter int BASE = 0,
    parameter int PW   = 16
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            req_valid,
    output logic            req_ready,
    input  logic [PW-1:0]   req_pos,
    output logic            done,
    output logic [1023:0]   cs,
    output logic [1023:0]   sn,
    output logic            rq_valid,
    input  logic            rq_ready,
    output logic [AW-1:0]   rq_addr,
    output logic [15:0]     rq_len,
    input  logic            rd_valid,
    output logic            rd_ready,
    input  logic [511:0]    rd_data
);
    typedef enum logic [1:0] {IDLE, REQ, DATA} st_t;
    st_t          st;
    logic [PW-1:0] p;
    logic [1:0]   wi;

    assign req_ready = st == IDLE;
    assign rq_valid  = st == REQ;
    assign rq_addr   = AW'(BASE + 4 * 32'(p));
    assign rq_len    = 16'd4;
    assign rd_ready  = st == DATA;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st   <= IDLE;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                IDLE: if (req_valid) begin
                    p  <= req_pos;
                    wi <= '0;
                    st <= REQ;
                end
                REQ:  if (rq_ready) st <= DATA;
                DATA: if (rd_valid) begin
                    case (wi)
                        2'd0:    cs[511:0]    <= rd_data;
                        2'd1:    cs[1023:512] <= rd_data;
                        2'd2:    sn[511:0]    <= rd_data;
                        default: sn[1023:512] <= rd_data;
                    endcase
                    wi <= wi + 2'd1;
                    if (wi == 2'd3) begin
                        st   <= IDLE;
                        done <= 1'b1;
                    end
                end
                default: st <= IDLE;
            endcase
        end
    end
endmodule
