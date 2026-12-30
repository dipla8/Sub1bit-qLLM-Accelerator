// O5 accel_core: the whole decode accelerator except the DDR controllers. Prompt ids in, generated ids out; no host
// work per token (FINAL PLAN step 4). Synthesizable; rtl/accel_sim.sv adds 4 simulated DDR channels, a board
// wrapper adds the shell's DDR / AXI ports instead.
//
//   token_ctrl   (O3 + O4) the token loop and the embedding-row fetch (the embedding is the bf16 lm_head: tied)
//   decoder_layer (L7)  one layer per command; NCH slices, one per memory channel
//   lm_head      (O2)  on every channel: int4 first pass over 1/NCH of the NV rows (lm_pstream) + K int8 candidate
//                      rows (lm_rfetch) -> the best of the NCH channel winners is the id
//   rope_fetch         the RoPE row of the token's position, fetched before its layer 0
//   weight_streamer xNCH (M2) each channel's weight records, looping over the NL layers; every OCN-th word comes from
//                      on-chip UltraRAM (OCN = 0: all from DDR)
// Glue: the token loop's l_* (start layer l_idx at l_pos) becomes a LAYER command (with the RoPE fetch first for
// layer 0; c_load on layer 0 takes the embedding row from token_ctrl's x_*), l_done the engine's done. h_* becomes
// a FINAL command (final norm -> lm_head x_*) and starts the NCH int4 streams; lm_head's m_* is the loop's hr_*.
//
// Memory: NCH channels (4 = the DDR4 boards; 8 = 8 slices and 8 lm_head units, for HBM), 3 read ports each (port 3c+0
// weights, 3c+1 KV cache, 3c+2 aux) and one write port (KV). The KV cache is on channels 0-3 only: with NCH = 8 the KV
// ports of channels 4-7 are never used.
//   each channel: weight blob at 0 (NL * WPL words), KV cache at KVBASE, aux region at AUXBASE (golden/images.py and
//   accel_golden.aux_image build all of these). Vocabulary row r is on channel r % NCH, as its row i = r / NCH.
//   aux region: int4 lm_head groups at P_BASE, int8 lm_head rows at R_BASE + i * 33, then at T_BASE on channel 0 the
//   embedding rows (T_BASE + id * 64) and on channel 1 the RoPE table (T_BASE + 4 * pos). rd_share puts them on the
//   one aux port: a token uses its embedding and RoPE rows before its layers, the int4 rows after them, the int8
//   rows after those, and the next embedding row only once the id is known.
// Parameter memories of the engine: pw_* (decoder_layer header), written once by the host before `start`.
// wr_quiet: every accepted KV write is visible to reads (always 1 on ddr_model; on AXI, no B response outstanding).
// A layer is reported done only after it, so the next token's KV read of that layer sees this token's K/V.
// ws_run: the weight streamers run (from layer 0, word 0) only while it is high: low until the DDR images and the
// bank addresses are valid, and low between runs so every run starts aligned with layer 0.
// ws_load: stable while ws_run is low; 1 = the next run first loads the on-chip weights from DDR (needed once).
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
    parameter int WPL       = 24224,
    parameter int KVBASE    = 0,
    parameter int AUXBASE   = 0,
    parameter int OCN       = 7,
    parameter int NCH       = 4             // memory channels = slices = lm_head units; WPL is per slice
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
    input  logic                ws_load,
    output logic [3*NCH-1:0]    rq_valid,
    input  logic [3*NCH-1:0]    rq_ready,
    output logic [3*NCH*AW-1:0] rq_addr,
    output logic [3*NCH*16-1:0] rq_len,
    input  logic [3*NCH-1:0]    rd_valid,
    output logic [3*NCH-1:0]    rd_ready,
    input  logic [3*NCH*512-1:0] rd_data,
    output logic [NCH-1:0]      wr_valid,
    input  logic [NCH-1:0]      wr_ready,
    output logic [NCH*AW-1:0]   wr_addr,
    output logic [NCH*512-1:0]  wr_data,
    output logic [NCH*64-1:0]   wr_strb
);
    localparam int LIW = (NL > 1) ? $clog2(NL) : 1;
    localparam int NKV    = 4;                                     // KV channels
    localparam int NVC    = (NV + NCH - 1) / NCH;                       // lm_head rows per channel (channel 0: the most)
    localparam int P_BASE = AUXBASE;
    localparam int R_BASE = P_BASE + NVC * 16 + (NVC + 63) / 64;   // after the int4 rows and their scale words
    localparam int T_BASE = R_BASE + NVC * 33;

    initial assert (NCH >= NKV && (1 << $clog2(NCH)) == NCH) else $error("accel_core: NCH must be a power of two, at least 4");

    // the channels' own tables on the aux ports: 0 = embedding rows (channel 0), 1 = RoPE rows (channel 1)
    logic [1:0]       tq_v, tq_r, td_v, td_r;
    logic [2*AW-1:0]  tq_a;
    logic [2*16-1:0]  tq_l;
    logic [2*512-1:0] td_d;

    // ---------------------------------------------------------------- token loop + embedding fetch (channel 0 aux)
    logic            l_valid, l_ready, l_done, h_valid, h_ready, hr_valid, hr_ready;
    logic [LIW-1:0]  l_idx;
    logic [PW-1:0]   l_pos, h_pos;
    logic [IDW-1:0]  hr_id;
    logic            x_valid, x_ready, x_last;
    logic [511:0]    x_data;

    token_ctrl #(.NL(NL), .IDW(IDW), .PW(PW), .NGW(NGW), .PMAX(PMAX), .NW(64), .AW(AW), .BASE(T_BASE)) u_tok (
        .clk, .rst_n, .start, .plen, .max_new, .eos, .busy, .p_valid, .p_ready, .p_id,
        .rq_valid(tq_v[0]), .rq_ready(tq_r[0]), .rq_addr(tq_a[0 +: AW]), .rq_len(tq_l[0 +: 16]),
        .rd_valid(td_v[0]), .rd_ready(td_r[0]), .rd_data(td_d[0 +: 512]),
        .x_valid, .x_ready, .x_data, .x_last,
        .l_valid, .l_ready, .l_idx, .l_pos, .l_done, .h_valid, .h_ready, .h_pos,
        .hr_valid, .hr_ready, .hr_id, .o_valid, .o_ready, .o_id, .o_last
    );

    // ---------------------------------------------------------------- RoPE rows (channel 1 aux)
    logic            rf_v, rf_r, rf_done;
    logic [1023:0]   cs, sn;
    rope_fetch #(.AW(AW), .BASE(T_BASE), .PW(PW)) u_rope (
        .clk, .rst_n, .req_valid(rf_v), .req_ready(rf_r), .req_pos(l_pos), .done(rf_done), .cs, .sn,
        .rq_valid(tq_v[1]), .rq_ready(tq_r[1]), .rq_addr(tq_a[AW +: AW]), .rq_len(tq_l[16 +: 16]),
        .rd_valid(td_v[1]), .rd_ready(td_r[1]), .rd_data(td_d[512 +: 512])
    );

    // ---------------------------------------------------------------- weight streams (port 3c) and the engine
    logic [NCH-1:0]     w_v, w_r;
    logic [NCH*512-1:0] w_d;
    logic [NKV-1:0]     kq_v, kq_r, kd_v, kd_r;
    logic [NKV*512-1:0] kd_d;
    logic [NKV*AW-1:0]  kq_a;
    logic [NKV*16-1:0]  kq_l;
    for (genvar c = 0; c < NCH; c++) begin : ch
        weight_streamer #(.AW(AW), .BASE(0), .NWORDS(NL * WPL), .BURST(64), .FD(256), .OCN(OCN)) u_ws (
            .clk, .rst_n(rst_n && ws_run), .oc_load(ws_load), .rq_valid(rq_valid[3*c]), .rq_ready(rq_ready[3*c]), .rq_addr(rq_addr[3*c*AW +: AW]),
            .rq_len(rq_len[3*c*16 +: 16]), .rd_valid(rd_valid[3*c]), .rd_ready(rd_ready[3*c]),
            .rd_data(rd_data[3*c*512 +: 512]), .m_valid(w_v[c]), .m_ready(w_r[c]), .m_data(w_d[c*512 +: 512])
        );
        if (c < NKV) begin : kv
            assign rq_valid[3*c+1]               = kq_v[c];
            assign kq_r[c]                       = rq_ready[3*c+1];
            assign rq_addr[(3*c+1)*AW +: AW]     = kq_a[c*AW +: AW];
            assign rq_len[(3*c+1)*16 +: 16]      = kq_l[c*16 +: 16];
            assign kd_v[c]                       = rd_valid[3*c+1];
            assign rd_ready[3*c+1]               = kd_r[c];
            assign kd_d[c*512 +: 512]            = rd_data[(3*c+1)*512 +: 512];
        end else begin : nokv
            assign rq_valid[3*c+1]               = 1'b0;
            assign rq_addr[(3*c+1)*AW +: AW]     = '0;
            assign rq_len[(3*c+1)*16 +: 16]      = '0;
            assign rd_ready[3*c+1]               = 1'b1;
            assign wr_valid[c]                   = 1'b0;
            assign wr_addr[c*AW +: AW]           = '0;
            assign wr_data[c*512 +: 512]         = '0;
            assign wr_strb[c*64 +: 64]           = '0;
            wire unused_k = &{1'b0, rq_ready[3*c+1], rd_valid[3*c+1], rd_data[(3*c+1)*512 +: 512], wr_ready[c]};
        end
    end

    logic            c_valid, c_ready, c_load, e_done, e_busy, f_valid, f_ready;
    logic [1:0]      c_op;
    logic [PW-1:0]   c_pos;
    logic [511:0]    f_data;
    decoder_layer #(.NL(NL), .LW(LW), .PW(PW), .PMAX(PMAX), .AW(AW), .KVBASE(KVBASE), .NS(NCH)) u_layer (
        .clk, .rst_n, .c_valid, .c_ready, .c_op, .c_layer(LW'(l_idx)), .c_pos, .c_load, .done(e_done), .busy(e_busy),
        .cs, .sn, .x_valid, .x_ready, .x_data, .f_valid, .f_ready, .f_data, .pw_valid, .pw_addr, .pw_data,
        .w_valid(w_v), .w_ready(w_r), .w_data(w_d),
        .kq_valid(kq_v), .kq_ready(kq_r), .kq_addr(kq_a), .kq_len(kq_l), .kd_valid(kd_v), .kd_ready(kd_r),
        .kd_data(kd_d), .kw_valid(wr_valid[NKV-1:0]), .kw_ready(wr_ready[NKV-1:0]),
        .kw_addr(wr_addr[NKV*AW-1:0]), .kw_data(wr_data[NKV*512-1:0]), .kw_strb(wr_strb[NKV*64-1:0])
    );

    // ---------------------------------------------------------------- lm_head on all channels (aux ports)
    logic [NCH-1:0]     ps_busy, pp_v, pp_r, cc_v, cc_r, rr_v, rr_r;
    logic [NCH*512-1:0] pp_d, rr_d;
    logic [NCH*8-1:0]   pp_a;
    logic [NCH*IDW-1:0] cc_i, rr_i;
    logic [NCH*16-1:0]  rr_s;
    logic               ps_start;
    for (genvar c = 0; c < NCH; c++) begin : lm
        // port 3c+2: 0 = the channel's own table (embedding / RoPE rows), 1 = int4 rows, 2 = int8 candidate rows
        logic [2:0]      sq_v, sq_r, sd_v, sd_r;
        logic [3*AW-1:0] sq_a;
        logic [3*16-1:0] sq_l;
        logic [511:0]    sd_d;
        rd_share #(.N(3), .AW(AW)) u_sh (
            .clk, .rst_n, .s_rq_valid(sq_v), .s_rq_ready(sq_r), .s_rq_addr(sq_a), .s_rq_len(sq_l),
            .s_rd_valid(sd_v), .s_rd_ready(sd_r), .s_rd_data(sd_d),
            .m_rq_valid(rq_valid[3*c+2]), .m_rq_ready(rq_ready[3*c+2]), .m_rq_addr(rq_addr[(3*c+2)*AW +: AW]),
            .m_rq_len(rq_len[(3*c+2)*16 +: 16]), .m_rd_valid(rd_valid[3*c+2]), .m_rd_ready(rd_ready[3*c+2]),
            .m_rd_data(rd_data[(3*c+2)*512 +: 512])
        );
        if (c < 2) begin : tab
            assign sq_v[0]        = tq_v[c];
            assign tq_r[c]        = sq_r[0];
            assign sq_a[0 +: AW]  = tq_a[c*AW +: AW];
            assign sq_l[0 +: 16]  = tq_l[c*16 +: 16];
            assign td_v[c]        = sd_v[0];
            assign sd_r[0]        = td_r[c];
            assign td_d[c*512 +: 512] = sd_d;
        end else begin : notab
            assign sq_v[0]        = 1'b0;
            assign sq_a[0 +: AW]  = '0;
            assign sq_l[0 +: 16]  = '0;
            assign sd_r[0]        = 1'b1;
            wire unused_t = &{1'b0, sq_r[0], sd_v[0]};
        end
        lm_pstream #(.AW(AW), .BASE(P_BASE), .NV((NV + NCH - 1 - c) / NCH), .H(2048)) u_ps (
            .clk, .rst_n, .start(ps_start), .busy(ps_busy[c]),
            .rq_valid(sq_v[1]), .rq_ready(sq_r[1]), .rq_addr(sq_a[AW +: AW]), .rq_len(sq_l[16 +: 16]),
            .rd_valid(sd_v[1]), .rd_ready(sd_r[1]), .rd_data(sd_d),
            .p_valid(pp_v[c]), .p_ready(pp_r[c]), .p_data(pp_d[c*512 +: 512]), .p_a(pp_a[c*8 +: 8])
        );
        lm_rfetch #(.AW(AW), .BASE(R_BASE), .IW(IDW), .LGS($clog2(NCH))) u_rf (
            .clk, .rst_n, .c_valid(cc_v[c]), .c_ready(cc_r[c]), .c_idx(cc_i[c*IDW +: IDW]),
            .rq_valid(sq_v[2]), .rq_ready(sq_r[2]), .rq_addr(sq_a[2*AW +: AW]), .rq_len(sq_l[32 +: 16]),
            .rd_valid(sd_v[2]), .rd_ready(sd_r[2]), .rd_data(sd_d), .r_valid(rr_v[c]), .r_ready(rr_r[c]),
            .r_data(rr_d[c*512 +: 512]), .r_scale(rr_s[c*16 +: 16]), .r_idx(rr_i[c*IDW +: IDW])
        );
    end
    lm_head #(.H(2048), .NV(NV), .NCH(NCH), .K(K), .PL(32), .IW(IDW)) u_lm (
        .clk, .rst_n, .x_valid(f_valid), .x_ready(f_ready), .x_h(f_data),
        .p_valid(pp_v), .p_ready(pp_r), .p_data(pp_d), .p_a(pp_a), .c_valid(cc_v), .c_ready(cc_r), .c_idx(cc_i),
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
    wire unused_ok = &{1'b0, x_last, ps_busy, e_busy};
endmodule
