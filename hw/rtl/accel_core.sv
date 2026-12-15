// O5 accel_core: the whole decode accelerator except the DDR controllers. Prompt ids in, generated ids out; no host
// work per token (FINAL PLAN step 4). Synthesizable; rtl/accel_sim.sv adds 4 simulated DDR channels, a board
// wrapper adds the shell's DDR / AXI ports instead.
//
//   token_ctrl   (O3 + O4) the token loop and the embedding-row fetch (the embedding is the bf16 lm_head: tied)
//   decoder_layer (L7)  one layer per command; 4 slices, one per DDR channel
//   v4_lmhead    (O2)  int4 first pass over NV rows (lm_pstream) + K int8 candidate rows (lm_rfetch) -> the id
//   rope_fetch         the RoPE row of the token's position, fetched before its layer 0
//   weight_streamer x4 (M2) each channel's weight records, looping over the NL layers
// Glue: the token loop's l_* (start layer l_idx at l_pos) becomes a LAYER command (with the RoPE fetch first for
// layer 0; c_load on layer 0 takes the embedding row from token_ctrl's x_*), l_done the engine's done. h_* becomes
// a FINAL command (final norm -> v4_lmhead x_*) and starts the int4 stream; v4's m_* is the loop's hr_*.
//
// DDR: 4 channels, 3 read ports each (port 3c+0 weights, 3c+1 KV cache, 3c+2 aux) and one write port (KV).
//   aux ports: channel 0 embedding rows (EMB_BASE + id * 64), channel 1 RoPE table (ROPE_BASE + 4 * pos),
//              channel 2 int4 lm_head groups (P_BASE), channel 3 int8 lm_head rows (R_BASE + id * 33)
//   each channel: weight blob at 0 (NL * WPL words), KV cache at KVBASE (golden/images.py builds all of these)
// Parameter memories of the engine: pw_* (decoder_layer header), written once by the host before `start`.
// wr_quiet: every accepted KV write is visible to reads (always 1 on ddr_model; on AXI, no B response outstanding).
// A layer is reported done only after it, so the next token's KV read of that layer sees this token's K/V.
// ws_run: the weight streamers run (from layer 0, word 0) only while it is high: low until the DDR images and the
// bank addresses are valid, and low between runs so every run starts aligned with layer 0.
// One lm_head slice (NV rows, V0 = 0): the reduced-vocabulary configuration of tb/accel. The full vocabulary splits
// the rows over the 4 channels with a merge of the 4 top-K lists (not built: PROGRESS.md O2 note).
module accel_core #(
    parameter int NL        = 28,
    parameter int LW        = 5,
    parameter int NV        = 1024,
    parameter int K         = 64,
    parameter int IDW       = 18,
    parameter int PW        = 16,
    parameter int NGW       = 16,
    parameter int PMAX      = 2048,
    parameter int AW        = 20,
    parameter int WPL       = 23936,
    parameter int KVBASE    = 0,
    parameter int EMB_BASE  = 0,
    parameter int ROPE_BASE = 0,
    parameter int P_BASE    = 0,
    parameter int R_BASE    = 0
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                start,
    input  logic [PW-1:0]       plen,
    input  logic [NGW-1:0]      max_new,
    input  logic [IDW-1:0]      eos,
    output logic                busy,
    input  logic                p_valid,
    output logic                p_ready,
    input  logic [IDW-1:0]      p_id,
    output logic                o_valid,
    input  logic                o_ready,
    output logic [IDW-1:0]      o_id,
    output logic                o_last,
    input  logic                pw_valid,
    input  logic [17:0]         pw_addr,
    input  logic [511:0]        pw_data,
    input  logic                wr_quiet,
    input  logic                ws_run,
    output logic [11:0]         rq_valid,
    input  logic [11:0]         rq_ready,
    output logic [12*AW-1:0]    rq_addr,
    output logic [12*16-1:0]    rq_len,
    input  logic [11:0]         rd_valid,
    output logic [11:0]         rd_ready,
    input  logic [12*512-1:0]   rd_data,
    output logic [3:0]          wr_valid,
    input  logic [3:0]          wr_ready,
    output logic [4*AW-1:0]     wr_addr,
    output logic [4*512-1:0]    wr_data,
    output logic [4*64-1:0]     wr_strb
);
    localparam int LIW = (NL > 1) ? $clog2(NL) : 1;

    // ---------------------------------------------------------------- token loop + embedding fetch (channel 0 aux)
    logic            l_valid, l_ready, l_done, h_valid, h_ready, hr_valid, hr_ready;
    logic [LIW-1:0]  l_idx;
    logic [PW-1:0]   l_pos, h_pos;
    logic [IDW-1:0]  hr_id;
    logic            x_valid, x_ready, x_last;
    logic [511:0]    x_data;

    token_ctrl #(.NL(NL), .IDW(IDW), .PW(PW), .NGW(NGW), .PMAX(PMAX), .NW(64), .AW(AW), .BASE(EMB_BASE)) u_tok (
        .clk, .rst_n, .start, .plen, .max_new, .eos, .busy, .p_valid, .p_ready, .p_id,
        .rq_valid(rq_valid[2]), .rq_ready(rq_ready[2]), .rq_addr(rq_addr[2*AW +: AW]), .rq_len(rq_len[2*16 +: 16]),
        .rd_valid(rd_valid[2]), .rd_ready(rd_ready[2]), .rd_data(rd_data[2*512 +: 512]),
        .x_valid, .x_ready, .x_data, .x_last,
        .l_valid, .l_ready, .l_idx, .l_pos, .l_done, .h_valid, .h_ready, .h_pos,
        .hr_valid, .hr_ready, .hr_id, .o_valid, .o_ready, .o_id, .o_last
    );

    // ---------------------------------------------------------------- RoPE rows (channel 1 aux)
    logic            rf_v, rf_r, rf_done;
    logic [1023:0]   cs, sn;
    rope_fetch #(.AW(AW), .BASE(ROPE_BASE), .PW(PW)) u_rope (
        .clk, .rst_n, .req_valid(rf_v), .req_ready(rf_r), .req_pos(l_pos), .done(rf_done), .cs, .sn,
        .rq_valid(rq_valid[5]), .rq_ready(rq_ready[5]), .rq_addr(rq_addr[5*AW +: AW]), .rq_len(rq_len[5*16 +: 16]),
        .rd_valid(rd_valid[5]), .rd_ready(rd_ready[5]), .rd_data(rd_data[5*512 +: 512])
    );

    // ---------------------------------------------------------------- weight streams (port 3c) and the engine
    logic [3:0]       w_v, w_r, kq_v, kq_r, kd_v, kd_r;
    logic [4*512-1:0] w_d, kd_d;
    logic [4*AW-1:0]  kq_a;
    logic [4*16-1:0]  kq_l;
    for (genvar c = 0; c < 4; c++) begin : ch
        weight_streamer #(.AW(AW), .BASE(0), .NWORDS(NL * WPL), .BURST(64), .FD(256)) u_ws (
            .clk, .rst_n(rst_n && ws_run), .rq_valid(rq_valid[3*c]), .rq_ready(rq_ready[3*c]), .rq_addr(rq_addr[3*c*AW +: AW]),
            .rq_len(rq_len[3*c*16 +: 16]), .rd_valid(rd_valid[3*c]), .rd_ready(rd_ready[3*c]),
            .rd_data(rd_data[3*c*512 +: 512]), .m_valid(w_v[c]), .m_ready(w_r[c]), .m_data(w_d[c*512 +: 512])
        );
        assign rq_valid[3*c+1]               = kq_v[c];
        assign kq_r[c]                       = rq_ready[3*c+1];
        assign rq_addr[(3*c+1)*AW +: AW]     = kq_a[c*AW +: AW];
        assign rq_len[(3*c+1)*16 +: 16]      = kq_l[c*16 +: 16];
        assign kd_v[c]                       = rd_valid[3*c+1];
        assign rd_ready[3*c+1]               = kd_r[c];
        assign kd_d[c*512 +: 512]            = rd_data[(3*c+1)*512 +: 512];
    end

    logic            c_valid, c_ready, c_load, e_done, e_busy, f_valid, f_ready;
    logic [1:0]      c_op;
    logic [PW-1:0]   c_pos;
    logic [511:0]    f_data;
    decoder_layer #(.NL(NL), .LW(LW), .PW(PW), .PMAX(PMAX), .AW(AW), .KVBASE(KVBASE)) u_layer (
        .clk, .rst_n, .c_valid, .c_ready, .c_op, .c_layer(LW'(l_idx)), .c_pos, .c_load, .done(e_done), .busy(e_busy),
        .cs, .sn, .x_valid, .x_ready, .x_data, .f_valid, .f_ready, .f_data, .pw_valid, .pw_addr, .pw_data,
        .w_valid(w_v), .w_ready(w_r), .w_data(w_d),
        .kq_valid(kq_v), .kq_ready(kq_r), .kq_addr(kq_a), .kq_len(kq_l), .kd_valid(kd_v), .kd_ready(kd_r),
        .kd_data(kd_d), .kw_valid(wr_valid), .kw_ready(wr_ready), .kw_addr(wr_addr), .kw_data(wr_data),
        .kw_strb(wr_strb)
    );

    // ---------------------------------------------------------------- lm_head (int4 stream: ch 2 aux, rows: ch 3 aux)
    logic            ps_start, ps_busy, pp_v, pp_r, cc_v, cc_r, cc_l, rr_v, rr_r;
    logic [511:0]    pp_d, rr_d;
    logic [7:0]      pp_a;
    logic [IDW-1:0]  cc_i, rr_i;
    logic [15:0]     rr_s;
    lm_pstream #(.AW(AW), .BASE(P_BASE), .NV(NV), .H(2048)) u_ps (
        .clk, .rst_n, .start(ps_start), .busy(ps_busy),
        .rq_valid(rq_valid[8]), .rq_ready(rq_ready[8]), .rq_addr(rq_addr[8*AW +: AW]), .rq_len(rq_len[8*16 +: 16]),
        .rd_valid(rd_valid[8]), .rd_ready(rd_ready[8]), .rd_data(rd_data[8*512 +: 512]),
        .p_valid(pp_v), .p_ready(pp_r), .p_data(pp_d), .p_a(pp_a)
    );
    lm_rfetch #(.AW(AW), .BASE(R_BASE), .IW(IDW)) u_rf (
        .clk, .rst_n, .c_valid(cc_v), .c_ready(cc_r), .c_idx(cc_i),
        .rq_valid(rq_valid[11]), .rq_ready(rq_ready[11]), .rq_addr(rq_addr[11*AW +: AW]),
        .rq_len(rq_len[11*16 +: 16]), .rd_valid(rd_valid[11]), .rd_ready(rd_ready[11]),
        .rd_data(rd_data[11*512 +: 512]), .r_valid(rr_v), .r_ready(rr_r), .r_data(rr_d), .r_scale(rr_s), .r_idx(rr_i)
    );
    v4_lmhead #(.H(2048), .NV(NV), .V0(0), .K(K), .PL(32), .IW(IDW)) u_lm (
        .clk, .rst_n, .x_valid(f_valid), .x_ready(f_ready), .x_h(f_data),
        .p_valid(pp_v), .p_ready(pp_r), .p_data(pp_d), .p_a(pp_a),
        .c_valid(cc_v), .c_ready(cc_r), .c_idx(cc_i), .c_last(cc_l),
        .r_valid(rr_v), .r_ready(rr_r), .r_data(rr_d), .r_scale(rr_s), .r_idx(rr_i),
        .m_valid(hr_valid), .m_ready(hr_ready), .m_idx(hr_id)
    );

    // ---------------------------------------------------------------- glue: token loop -> engine commands
    typedef enum logic [2:0] {G_IDLE, G_ROPE, G_RWAIT, G_LCMD, G_LRUN, G_LQ, G_HCMD} gst_t;
    gst_t gst;

    assign rf_v     = gst == G_ROPE;
    assign c_valid  = gst == G_LCMD || gst == G_HCMD;
    assign c_op     = (gst == G_HCMD) ? 2'd1 : 2'd0;
    assign c_pos    = (gst == G_HCMD) ? h_pos : l_pos;
    assign c_load   = l_idx == '0;
    assign l_ready  = gst == G_LCMD && c_ready;
    assign h_ready  = gst == G_HCMD && c_ready;
    assign ps_start = h_ready;
    assign l_done   = gst == G_LQ && wr_quiet;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gst <= G_IDLE;
        end else begin
            case (gst)
                G_IDLE:  if (l_valid)      gst <= (l_idx == '0) ? G_ROPE : G_LCMD;
                         else if (h_valid) gst <= G_HCMD;
                G_ROPE:  if (rf_r)         gst <= G_RWAIT;
                G_RWAIT: if (rf_done)      gst <= G_LCMD;
                G_LCMD:  if (c_ready)      gst <= G_LRUN;
                G_LRUN:  if (e_done)       gst <= G_LQ;
                G_LQ:    if (wr_quiet)     gst <= G_IDLE;
                G_HCMD:  if (c_ready)      gst <= G_IDLE;
                default:                   gst <= G_IDLE;
            endcase
        end
    end
    wire unused_ok = &{1'b0, x_last, cc_l, ps_busy, e_busy};
endmodule
