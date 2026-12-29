// O5 rd_share: N readers on one DDR read port (the ddr_model / axi_bridge interface: request = address + length,
// data in request order). Requests are taken one per cycle at most, the lowest index first, and registered; each
// one's reader and length wait in a TD-deep FIFO, and the returning words go to the reader at its head.
// A reader that does not take its words holds up the readers behind it, so no reader may wait for a word that is
// queued behind another's (accel_core: a channel's embedding / RoPE row, int4 rows and int8 rows never overlap).
module rd_share #(
    parameter int N  = 3,
    parameter int AW = 20,
    parameter int TD = 8
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic [N-1:0]      s_rq_valid,
    output logic [N-1:0]      s_rq_ready,
    input  logic [N*AW-1:0]   s_rq_addr,
    input  logic [N*16-1:0]   s_rq_len,
    output logic [N-1:0]      s_rd_valid,
    input  logic [N-1:0]      s_rd_ready,
    output logic [511:0]      s_rd_data,          // shared by all readers
    output logic              m_rq_valid,
    input  logic              m_rq_ready,
    output logic [AW-1:0]     m_rq_addr,
    output logic [15:0]       m_rq_len,
    input  logic              m_rd_valid,
    output logic              m_rd_ready,
    input  logic [511:0]      m_rd_data
);
    localparam int SW = (N > 1) ? $clog2(N) : 1;

    logic          room, t_rdy, t_v, any, last;
    logic [SW-1:0] pick, head;
    logic [15:0]   hlen, wi;
    logic [$clog2(TD+1)-1:0] unused_cnt;

    always_comb begin
        pick = '0;
        for (int i = N - 1; i >= 0; i--) if (s_rq_valid[i]) pick = SW'(i);
    end
    assign any  = |s_rq_valid;
    assign room = (!m_rq_valid || m_rq_ready) && t_rdy;
    for (genvar i = 0; i < N; i++) begin : rdr
        assign s_rq_ready[i] = room && any && pick == SW'(i);
        assign s_rd_valid[i] = m_rd_valid && t_v && head == SW'(i);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            m_rq_valid <= 1'b0;
        end else if (room && any) begin
            m_rq_valid <= 1'b1;
        end else if (m_rq_ready) begin
            m_rq_valid <= 1'b0;
        end
        if (room && any) begin
            m_rq_addr <= s_rq_addr[32'(pick) * AW +: AW];
            m_rq_len  <= s_rq_len[32'(pick) * 16 +: 16];
        end
    end

    sync_fifo #(.W(SW + 16), .DEPTH(TD)) u_tag (
        .clk, .rst_n, .s_valid(room && any), .s_ready(t_rdy), .s_data({pick, s_rq_len[32'(pick) * 16 +: 16]}),
        .m_valid(t_v), .m_ready(m_rd_valid && m_rd_ready && last), .m_data({head, hlen}), .count(unused_cnt)
    );
    assign last       = wi == hlen - 16'd1;
    assign m_rd_ready = t_v && s_rd_ready[head];
    assign s_rd_data  = m_rd_data;
    always_ff @(posedge clk)
        if (!rst_n)                         wi <= '0;
        else if (m_rd_valid && m_rd_ready)  wi <= last ? '0 : wi + 16'd1;

    always_ff @(posedge clk) if (rst_n && m_rd_valid && !t_v) $error("rd_share: data without a request");
    wire unused_ok = &{1'b0, unused_cnt};
endmodule
