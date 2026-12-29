// O5 lm_rfetch: the lm_head's candidate rows (v4_lmhead c_* -> r_*). For each candidate index, one burst of 33 words
// at BASE + (idx >> LGS) * 33 (the channel holds every 2^LGS-th vocabulary row): [scale word: the row's bf16 scale in bits 15:0][32 words of int8 lanes]. Requests run ahead
// of the returning rows (up to TD candidates in flight; their indices wait in a FIFO); data words go out with the
// row's scale and index held on every word.
module lm_rfetch #(
    parameter int AW   = 20,
    parameter int BASE = 0,
    parameter int IW   = 18,
    parameter int LGS  = 0,
    parameter int TD   = 8
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            c_valid,
    output logic            c_ready,
    input  logic [IW-1:0]   c_idx,
    output logic            rq_valid,
    input  logic            rq_ready,
    output logic [AW-1:0]   rq_addr,
    output logic [15:0]     rq_len,
    input  logic            rd_valid,
    output logic            rd_ready,
    input  logic [511:0]    rd_data,
    output logic            r_valid,
    input  logic            r_ready,
    output logic [511:0]    r_data,
    output logic [15:0]     r_scale,
    output logic [IW-1:0]   r_idx
);
    logic          t_rdy, t_v;
    logic [5:0]    wi;
    logic [$clog2(TD+1)-1:0] t_cnt;

    // candidate -> address in 2 registered steps: c_idx comes out of the top-K list's K:1 mux, rq_* goes to a port mux
    logic          c1v, adv;
    logic [IW-1:0] c1i;
    assign adv      = c1v && t_rdy && (!rq_valid || rq_ready);
    assign c_ready  = !c1v || adv;
    assign rq_len   = 16'd33;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            c1v      <= 1'b0;
            rq_valid <= 1'b0;
        end else begin
            if (c_ready) c1v <= c_valid;
            if (adv)           rq_valid <= 1'b1;
            else if (rq_ready) rq_valid <= 1'b0;
        end
        if (c_ready) c1i <= c_idx;
        if (adv) rq_addr <= AW'(BASE + (32'(c1i) >> LGS) * 33);
    end

    sync_fifo #(.W(IW), .DEPTH(TD)) u_tag (
        .clk, .rst_n, .s_valid(adv), .s_ready(t_rdy), .s_data(c1i),
        .m_valid(t_v), .m_ready(rd_valid && rd_ready && wi == 6'd32), .m_data(r_idx), .count(t_cnt)
    );

    assign r_valid  = rd_valid && wi != '0;
    assign rd_ready = (wi == '0) || r_ready;
    assign r_data   = rd_data;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wi <= '0;
        end else if (rd_valid && rd_ready) begin
            if (wi == '0) r_scale <= rd_data[15:0];
            wi <= (wi == 6'd32) ? '0 : wi + 6'd1;
        end
    end
    always_ff @(posedge clk) if (rd_valid && !t_v) $error("lm_rfetch: row data without a pending index");
    wire unused_ok = &{1'b0, t_cnt};
endmodule
