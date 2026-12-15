// buf_reader: streams st_len words of a synchronous-read RAM (data one cycle after the address, as BRAM/URAM give
// it) as a valid/ready stream: st_base, st_base+1, ... The RAM lives in the caller; this unit drives its read
// address (re/ra) and takes its read data (rq). Reads run ahead into an FD-deep FIFO, so a consumer that is ready
// every cycle gets one word per cycle. One request at a time: st_ready is low from the request until its last word
// has left (m_last marks it), so the caller can attach a destination to the request with no per-word tags.
module buf_reader #(
    parameter int W  = 512,
    parameter int AW = 10,
    parameter int FD = 4
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            st_valid,
    output logic            st_ready,
    input  logic [AW-1:0]   st_base,
    input  logic [15:0]     st_len,
    output logic            re,
    output logic [AW-1:0]   ra,
    input  logic [W-1:0]    rq,
    output logic            m_valid,
    input  logic            m_ready,
    output logic [W-1:0]    m_data,
    output logic            m_last
);
    localparam int CW = $clog2(FD + 1);

    logic          busy, v1, l1, fifo_rdy;
    logic [15:0]   left;                 // words still to read
    logic [CW-1:0] fcnt;

    assign st_ready = !busy;
    assign re       = busy && left != '0 && (32'(fcnt) + 32'(v1)) < FD;

    sync_fifo #(.W(W + 1), .DEPTH(FD)) u_fifo (
        .clk, .rst_n, .s_valid(v1), .s_ready(fifo_rdy), .s_data({l1, rq}),
        .m_valid, .m_ready, .m_data({m_last, m_data}), .count(fcnt)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            v1   <= 1'b0;
            left <= '0;
        end else begin
            v1 <= re;
            l1 <= left == 16'd1;
            if (st_valid && st_ready) begin
                busy <= st_len != '0;
                left <= st_len;
                ra   <= st_base;
            end else if (re) begin
                left <= left - 16'd1;
                ra   <= ra + AW'(1);
            end
            if (m_valid && m_ready && m_last) busy <= 1'b0;
        end
    end

    always_ff @(posedge clk) if (v1 && !fifo_rdy) $error("buf_reader: FIFO overflow");
endmodule
