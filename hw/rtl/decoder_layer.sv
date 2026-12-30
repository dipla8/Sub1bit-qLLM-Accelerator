// L7 decoder_layer: the layer engine. One Qwen3-1.7B decoder layer for one token, on NS slices (4: one per DDR
// channel; 8 with more memory channels) and 4 KV channels, bit-exact with hw/golden/layer_golden.decoder_layer. FINAL PLAN steps 1-3 put together.
//
// Commands (c_*; one at a time, `done` pulses when it has finished):
//   op 0 LAYER  layer slot c_layer at position c_pos. With c_load the hidden state h is first taken from x_* (the
//               embedding row: 64 beats of 32 bf16); otherwise h is the previous LAYER's result, kept in HBUF.
//   op 1 FINAL  f_* <- rmsnorm(h, final_norm)  (64 beats, for the lm_head)
//   op 2 DUMP   f_* <- h                       (64 beats, debug / tests)
// cs / sn: the RoPE row of c_pos (64 bf16 each), held stable while a LAYER runs.
//
// One LAYER, as data moves (everything below runs concurrently; only data dependencies order it):
//   x1 = rmsnorm(h, w_in)                     HBUF + w_in -> rmsnorm2048 -> XBUF
//   q, k, v = linear(x1)                      XBUF + s_pre -> x_feed -> NS slices -> slice_reduce -> out_conv (s_post) -> router
//     q, k heads -> rmsnorm128 (q_norm / k_norm) -> rope -> fwht: q (bf16) -> QB of its channel, k (int8) -> kv_cache
//     v heads    -> rope (bypass)            -> fwht: v (int8) -> kv_cache
//   attention: channel c runs KV heads 2c, 2c+1 (q heads 4c .. 4c+3): kv_cache streams tokens 0..pos-1 from DDR and
//              then the current token into attn_head; the outputs go through fwht (bf16) into OBUF
//   a = linear_o(OBUF); h1 = h + a -> HBUF;   x2 = rmsnorm(h1, w_post) -> XBUF
//   g = linear_gate(x2) -> GBUF;  u = linear_up(x2);  m = silu(g) * u -> MBUF
//   d = linear_down(MBUF); h2 = h1 + d -> HBUF; done (once every kv_cache has written its token)
// The 7 x vectors go to the slices in the order q k v o gate up down (the weight streams hold the records in that
// order), each as soon as its source buffer is complete. The out_conv outputs (640 beats per layer) are routed by
// their index: q 0-63, k 64-95, v 96-127, o 128-191, gate 192-383, up 384-575, down 576-639.
// Shared units serve in a fixed order: rope takes 24 heads from rmsnorm128 then 8 v heads; fwht takes those 32
// heads, then the 16 attention output heads. No unit waits on a later one, so the order cannot deadlock.
//
// Parameter memories (written through pw_*, address {region[1:0], offset[15:0]}; on chip: URAM on the U250):
//   0 s_pre   slot*576 + [q 0, k 64, v 128, o 192, gate 256, up 320, down 384 .. 575]    (32 bf16 per word)
//   1 s_post  slot*640 + [q 0, k 64, v 96, o 128, gate 192, up 384, down 576 .. 639]
//   2 norms   slot*128 + [w_in 0, w_post 64];  final_norm at NL*128
//   3 qk      slot*8   + [q_norm 0, k_norm 4]
// Memory: w_* = slice s's weight words (from a weight_streamer); kq/kd/kw = channel c's kv_cache.
// Slices take format parameters XW/GROUP/DZ/SHW (F16 default), ranks per slice RQ (q, o), RK (k, v), RG (mlp).
module decoder_layer #(
    parameter int NL     = 28,
    parameter int LW     = 5,
    parameter int PW     = 16,
    parameter int PMAX   = 2048,
    parameter int AW     = 20,
    parameter int KVBASE = 0,
    parameter int XW     = 16,
    parameter int GROUP  = 0,
    parameter int DZ     = 0,
    parameter int SHW    = 1,
    parameter int NS     = 4,
    parameter int RQ     = 992 / NS,
    parameter int RK     = 640 / NS,
    parameter int RG     = 1504 / NS
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 c_valid,
    output logic                 c_ready,
    input  logic [1:0]           c_op,
    input  logic [LW-1:0]        c_layer,
    input  logic [PW-1:0]        c_pos,
    input  logic                 c_load,
    output logic                 done,
    output logic                 busy,
    input  logic [64*16-1:0]     cs,
    input  logic [64*16-1:0]     sn,
    input  logic                 x_valid,
    output logic                 x_ready,
    input  logic [511:0]         x_data,
    output logic                 f_valid,
    input  logic                 f_ready,
    output logic [511:0]         f_data,
    input  logic                 pw_valid,
    input  logic [17:0]          pw_addr,
    input  logic [511:0]         pw_data,
    input  logic [NS-1:0]        w_valid,
    output logic [NS-1:0]        w_ready,
    input  logic [NS*512-1:0]    w_data,
    output logic [3:0]           kq_valid,
    input  logic [3:0]           kq_ready,
    output logic [4*AW-1:0]      kq_addr,
    output logic [4*16-1:0]      kq_len,
    input  logic [3:0]           kd_valid,
    output logic [3:0]           kd_ready,
    input  logic [4*512-1:0]     kd_data,
    output logic [3:0]           kw_valid,
    input  logic [3:0]           kw_ready,
    output logic [4*AW-1:0]      kw_addr,
    output logic [4*512-1:0]     kw_data,
    output logic [4*64-1:0]      kw_strb
);
    localparam int NC = 4, PL = 32, HD = 128, HPC = 2;      // NC: KV channels
    localparam int NBH = 64, NBI = 192;                    // beats of an H / I vector
    localparam int YW = 40, OW = 42, EW = 12;
    localparam int WXW = 4, RSW = $clog2(RG);
    localparam int SPD = NL * 576, SOD = NL * 640, NWD = NL * 128 + NBH, QKD = NL * 8;
    localparam int SPA = $clog2(SPD), SOA = $clog2(SOD), NWA = $clog2(NWD), QKA = $clog2(QKD);
    localparam logic [1:0] OP_LAYER = 2'd0, OP_FINAL = 2'd1;   // 2 = DUMP

    initial assert (RQ <= RG && RK <= RG && NS * RQ == 992 && NS * RK == 640 && NS * RG == 1504) else $error("decoder_layer: ranks");

    // ================================================================ command
    typedef enum logic [1:0] {S_IDLE, S_LOAD, S_RUN, S_OUT} st_t;
    st_t           st;
    logic [LW-1:0] lay;
    logic [PW-1:0] pos;
    logic          acc_cmd, acc_layer;
    logic [5:0]    lc;                                      // load beat
    logic [6:0]    fcnt;                                    // f beats out
    logic [7:0]    xwr;                                     // XBUF writes this layer (x1: 64, x2: 128)
    logic [6:0]    owr;                                     // OBUF writes
    logic [7:0]    mwr;                                     // MBUF writes
    logic [7:0]    hwc;                                     // HBUF writes by skip_add (h1: 64, h2: 128)
    logic          x1_done, x2_done, obuf_done, mbuf_done, h1_done, h2_done;
    logic [3:0]    kv_idle;

    assign c_ready   = st == S_IDLE;
    assign busy      = st != S_IDLE;
    assign acc_cmd   = c_valid && c_ready;
    assign acc_layer = acc_cmd && c_op == OP_LAYER;
    assign x_ready   = st == S_LOAD;
    assign x1_done   = xwr >= 8'd64;
    assign x2_done   = xwr >= 8'd128;
    assign obuf_done = owr == 7'd64;
    assign mbuf_done = mwr == 8'd192;
    assign h1_done   = hwc >= 8'd64;
    assign h2_done   = hwc >= 8'd128;

    // ================================================================ memories
    logic [511:0] hbuf [NBH], xbuf [NBH], obuf [NBH], gbuf [NBI], mbuf [NBI];
    logic [511:0] nwm [NWD], qkm [QKD];                      // s_pre, s_post: bram_sdp below

    always_ff @(posedge clk)
        if (pw_valid)
            case (pw_addr[17:16])
                2'd2:    nwm[NWA'(pw_addr[15:0])] <= pw_data;
                2'd3:    qkm[QKA'(pw_addr[15:0])] <= pw_data;
                default: ;
            endcase

    // ================================================================ HR: HBUF (+ norm weights) reader
    typedef enum logic [1:0] {D_RMS, D_SKIP, D_RAW} dst_t;
    dst_t          hdest;
    logic          rms2f;                                   // rmsnorm2048 output goes to f_* (FINAL)
    logic [2:0]    hr_step;
    logic [NWA-1:0] hnwb;
    logic          hr_go, hr_sr, hr_re, hr_v, hr_r, hr_l;
    logic [5:0]    hr_a;
    logic [1023:0] hr_q, hr_d;

    always_comb begin
        hr_go = 1'b0;
        if (st == S_RUN)
            hr_go = hr_step == 3'd0 || hr_step == 3'd1 || (hr_step == 3'd2 && h1_done) || hr_step == 3'd3;
        else if (st == S_OUT)
            hr_go = hr_step == 3'd5 || hr_step == 3'd6;
    end

    buf_reader #(.W(1024), .AW(6)) u_hr (
        .clk, .rst_n, .st_valid(hr_go), .st_ready(hr_sr), .st_base('0), .st_len(16'(NBH)),
        .re(hr_re), .ra(hr_a), .rq(hr_q), .m_valid(hr_v), .m_ready(hr_r), .m_data(hr_d), .m_last(hr_l)
    );
    always_ff @(posedge clk)
        if (hr_re) hr_q <= {nwm[hnwb + NWA'(hr_a)], hbuf[hr_a]};

    // ================================================================ XS: x vectors (+ s_pre) to the slices
    logic [2:0]     jx;
    logic [1:0]     jsrc;
    logic [WXW-1:0] jwxl, jwol;
    logic [RSW-1:0] jrsl;
    logic [SPA-1:0] jspb;
    logic           xs_go, xs_sr, xs_re, xs_v, xs_r, xs_l, jok;
    logic [7:0]     xs_a;
    logic [511:0]   xs_sp, xs_b1, xs_b2, xs_b3;              // s_pre word; buffer word 1, 2, 3 cycles after its read
    logic [1023:0]  xs_d;

    always_comb
        case (jx)
            3'd0, 3'd1, 3'd2: jok = x1_done;
            3'd3:             jok = obuf_done;
            3'd4, 3'd5:       jok = x2_done;
            3'd6:             jok = mbuf_done;
            default:          jok = 1'b0;
        endcase
    assign xs_go = st == S_RUN && jok;

    buf_reader #(.W(1024), .AW(8), .RL(3)) u_xs (
        .clk, .rst_n, .st_valid(xs_go), .st_ready(xs_sr), .st_base('0), .st_len((jx == 3'd6) ? 16'(NBI) : 16'(NBH)),
        .re(xs_re), .ra(xs_a), .rq({xs_sp, xs_b3}), .m_valid(xs_v), .m_ready(xs_r), .m_data(xs_d), .m_last(xs_l)
    );
    bram_sdp #(.W(512), .DEPTH(SPD)) u_spre (
        .clk, .we(pw_valid && pw_addr[17:16] == 2'd0), .wa(SPA'(pw_addr[15:0])), .wd(pw_data),
        .re(xs_re), .ra(jspb + SPA'(xs_a)), .q(xs_sp)
    );
    always_ff @(posedge clk) begin
        if (xs_re) xs_b1 <= (jsrc == 2'd1) ? obuf[xs_a[5:0]] : (jsrc == 2'd2) ? mbuf[xs_a] : xbuf[xs_a[5:0]];
        xs_b2 <= xs_b1;
        xs_b3 <= xs_b2;
    end

    always_ff @(posedge clk)
        if (xs_go && xs_sr) begin
            jspb <= SPA'(32'(lay) * 576 + ((jx == 3'd6) ? 384 : 64 * 32'(jx)));
            jsrc <= (jx == 3'd3) ? 2'd1 : (jx == 3'd6) ? 2'd2 : 2'd0;
            jwxl <= (jx == 3'd6) ? WXW'(11) : WXW'(3);
            jwol <= (jx == 3'd1 || jx == 3'd2) ? WXW'(1) : (jx == 3'd4 || jx == 3'd5) ? WXW'(11) : WXW'(3);
            jrsl <= (jx == 3'd0 || jx == 3'd3) ? RSW'(RQ - 1) : (jx == 3'd1 || jx == 3'd2) ? RSW'(RK - 1) : RSW'(RG - 1);
        end

    // ================================================================ slices -> slice_reduce -> out_conv
    logic [NS-1:0]          sl_mv, sl_mr;
    logic [NS*16*YW-1:0]    sl_y;
    logic [NS*EW-1:0]       sl_ez;
    logic                   sr_v, sr_r;
    logic [32*OW-1:0]       sr_y;
    logic signed [EW-1:0]   sr_ez;
    logic                   so_go, so_pend, so_sr, so_re, so_v, so_r, so_l;
    logic [SOA-1:0]         so_a;
    logic [511:0]           so_q, so_d;
    logic                   oc_v, oc_r;
    logic [511:0]           oc_d;

    // stage a once, for all slices
    logic [NS-1:0]          q_v, q_r, q_l;
    logic [NS*PL*XW-1:0]    q_q;
    logic [NS*SHW-1:0]      q_sh;
    logic [NS*EW-1:0]       q_ez;
    localparam int CFW = 2 * WXW + RSW;
    logic [NS*CFW-1:0]      q_cfg;
    x_feed #(.NS(NS), .IN(6144), .LANES(512), .PL(PL), .XW(XW), .GROUP(GROUP), .DZ(DZ), .SHW(SHW), .EW(EW), .XWW(WXW),
             .CW(WXW + RSW)) u_xf (
        .clk, .rst_n, .x_valid(xs_v), .x_ready(xs_r), .x_x(xs_d[511:0]), .x_sp(xs_d[1023:512]), .x_wxl(jwxl),
        .x_cfg({jwol, jrsl}), .q_valid(q_v), .q_ready(q_r), .q_q, .q_sh, .q_last(q_l), .q_ez, .q_cfg
    );
    for (genvar s = 0; s < NS; s++) begin : slice
        lowrank_slice #(.IN(6144), .OUT(6144), .RS(RG), .LANES(512), .XW(XW), .DZ(DZ), .SHW(SHW), .YW(YW), .PL(PL),
                        .EW(EW)) u_slice (
            .clk, .rst_n, .q_valid(q_v[s]), .q_ready(q_r[s]), .q_q(q_q[s*PL*XW +: PL*XW]), .q_sh(q_sh[s*SHW +: SHW]),
            .q_last(q_l[s]), .q_ez(q_ez[s*EW +: EW]), .q_cfg(q_cfg[s*CFW +: CFW]),
            .w_valid(w_valid[s]), .w_ready(w_ready[s]), .w_data(w_data[s*512 +: 512]),
            .m_valid(sl_mv[s]), .m_ready(sl_mr[s]), .m_y(sl_y[s*16*YW +: 16*YW]), .m_ez(sl_ez[s*EW +: EW])
        );
    end

    slice_reduce #(.NS(NS), .IL(16), .YW(YW), .OW(OW), .EW(EW)) u_reduce (
        .clk, .rst_n, .s_valid(sl_mv), .s_ready(sl_mr), .s_y(sl_y), .s_ez(sl_ez),
        .m_valid(sr_v), .m_ready(sr_r), .m_y(sr_y), .m_ez(sr_ez)
    );

    assign so_go = so_pend;
    buf_reader #(.W(512), .AW(SOA), .RL(3)) u_so (
        .clk, .rst_n, .st_valid(so_go), .st_ready(so_sr), .st_base(SOA'(32'(lay) * 640)), .st_len(16'd640),
        .re(so_re), .ra(so_a), .rq(so_q), .m_valid(so_v), .m_ready(so_r), .m_data(so_d), .m_last(so_l)
    );
    bram_sdp #(.W(512), .DEPTH(SOD)) u_spost (
        .clk, .we(pw_valid && pw_addr[17:16] == 2'd1), .wa(SOA'(pw_addr[15:0])), .wd(pw_data),
        .re(so_re), .ra(so_a), .q(so_q)
    );

    out_conv #(.LANES(32), .YW(OW), .OL(32), .EW(EW)) u_oc (
        .clk, .rst_n, .s_valid(sr_v), .s_ready(sr_r), .s_y(sr_y), .s_ez(sr_ez),
        .so_valid(so_v), .so_ready(so_r), .so_data(so_d),
        .m_valid(oc_v), .m_ready(oc_r), .m_out(oc_d)
    );

    // ================================================================ router of the 640 output beats
    logic [9:0] ob;
    logic       ph_qk, ph_v, ph_skip, ph_g, ph_u;
    assign ph_qk   = ob < 10'd96;
    assign ph_v    = ob >= 10'd96 && ob < 10'd128;
    assign ph_skip = (ob >= 10'd128 && ob < 10'd192) || (ob >= 10'd576 && ob < 10'd640);
    assign ph_g    = ob >= 10'd192 && ob < 10'd384;
    assign ph_u    = ob >= 10'd384 && ob < 10'd576;

    // rmsnorm2048 (x1, x2, final) and rmsnorm128 (q / k heads)
    logic         rn_sv, rn_sr, rn_mv, rn_mr;
    logic [511:0] rn_y;
    logic         qn_sv, qn_sr, qn_mv, qn_mr;
    logic [511:0] qn_y, qn_w;

    assign rn_sv = hr_v && hdest == D_RMS;
    assign rn_mr = rms2f ? f_ready : 1'b1;
    rmsnorm #(.N(2048), .PL(PL)) u_rn (
        .clk, .rst_n, .s_valid(rn_sv), .s_ready(rn_sr), .s_x(hr_d[511:0]), .s_w(hr_d[1023:512]),
        .m_valid(rn_mv), .m_ready(rn_mr), .m_y(rn_y)
    );

    assign qn_sv = oc_v && ph_qk;
    assign qn_w  = qkm[QKA'(32'(lay) * 8 + ((ob < 10'd64) ? 0 : 4) + 32'(ob[1:0]))];
    rmsnorm #(.N(HD), .PL(PL)) u_qn (
        .clk, .rst_n, .s_valid(qn_sv), .s_ready(qn_sr), .s_x(oc_d), .s_w(qn_w),
        .m_valid(qn_mv), .m_ready(qn_mr), .m_y(qn_y)
    );

    // skip_add (h + a, h1 + d) and silu_mul (silu(g) * u)
    logic         e0_sv, e0_sr, e0_mv, e1_sv, e1_sr, e1_mv;
    logic [511:0] e0_y, e1_y;
    logic         gr_go, gr_started, gr_sr, gr_re, gr_v, gr_r, gr_l;
    logic [7:0]   gr_a;
    logic [511:0] gr_q, gr_d;

    assign e0_sv = oc_v && ph_skip && hr_v && hdest == D_SKIP;
    ew_bf16 #(.OP(0), .PL(PL)) u_skip (
        .clk, .rst_n, .s_valid(e0_sv), .s_ready(e0_sr), .s_a(hr_d[511:0]), .s_b(oc_d),
        .m_valid(e0_mv), .m_ready(1'b1), .m_y(e0_y)
    );

    assign gr_go = st == S_RUN && !gr_started && ob >= 10'd384;
    buf_reader #(.W(512), .AW(8)) u_gr (
        .clk, .rst_n, .st_valid(gr_go), .st_ready(gr_sr), .st_base('0), .st_len(16'(NBI)),
        .re(gr_re), .ra(gr_a), .rq(gr_q), .m_valid(gr_v), .m_ready(gr_r), .m_data(gr_d), .m_last(gr_l)
    );
    always_ff @(posedge clk) if (gr_re) gr_q <= gbuf[gr_a];

    assign e1_sv = oc_v && ph_u && gr_v;
    assign gr_r  = e1_sr && oc_v && ph_u;
    ew_bf16 #(.OP(1), .PL(PL)) u_silu (
        .clk, .rst_n, .s_valid(e1_sv), .s_ready(e1_sr), .s_a(gr_d), .s_b(oc_d),
        .m_valid(e1_mv), .m_ready(1'b1), .m_y(e1_y)
    );

    // rope: 24 q/k heads from rmsnorm128, then 8 v heads straight from the router (bypass)
    logic [7:0]   rph;
    logic         rp_qk, rp_sv, rp_sr, rp_mv, rp_mr;
    logic [511:0] rp_y;
    assign rp_qk = rph < 8'd96;
    assign rp_sv = rp_qk ? qn_mv : (oc_v && ph_v);
    assign qn_mr = rp_qk && rp_sr;
    rope #(.HD(HD), .PL(PL)) u_rope (
        .clk, .rst_n, .cs, .sn, .s_valid(rp_sv), .s_ready(rp_sr), .s_x(rp_qk ? qn_y : oc_d), .s_byp(!rp_qk),
        .m_valid(rp_mv), .m_ready(rp_mr), .m_y(rp_y)
    );

    always_comb
        if (ph_qk)        oc_r = qn_sr;
        else if (ph_v)    oc_r = !rp_qk && rp_sr;
        else if (ph_skip) oc_r = e0_sr && hr_v && hdest == D_SKIP;
        else if (ph_g)    oc_r = 1'b1;
        else if (ph_u)    oc_r = e1_sr && gr_v;
        else              oc_r = 1'b0;

    always_comb
        case (hdest)
            D_RMS:   hr_r = rn_sr;
            D_SKIP:  hr_r = e0_sr && oc_v && ph_skip;
            default: hr_r = f_ready;
        endcase

    // fwht: 32 heads from rope (q bf16, k int8, v int8), then the 16 attention output heads (bf16)
    logic [7:0]   fb;
    logic         fw_rope, fw_sv, fw_sr, fw_mv, fw_mkv, fw_ml;
    logic [7:0]   fw_tag, fw_mtag;
    logic [511:0] fw_x, fw_md;
    logic [15:0]  fw_ms;
    logic [1:0]   fwc;
    logic         at_v, at_r;
    logic [511:0] at_d;
    logic [3:0]   at_qh;
    assign fw_rope = fb < 8'd128;
    assign fw_sv   = fw_rope ? rp_mv : at_v;
    assign fw_x    = fw_rope ? rp_y : at_d;
    assign fw_tag  = fw_rope ? {2'b00, fb[7:2]} : {4'b0010, at_qh};
    assign rp_mr   = fw_rope && fw_sr;
    assign at_r    = !fw_rope && fw_sr;
    fwht #(.HD(HD), .PL(PL), .TGW(8)) u_fwht (
        .clk, .rst_n, .s_valid(fw_sv), .s_ready(fw_sr), .s_x(fw_x), .s_kv(fw_rope && fb >= 8'd64), .s_tag(fw_tag),
        .m_valid(fw_mv), .m_ready(1'b1), .m_data(fw_md), .m_scale(fw_ms), .m_kv(fw_mkv), .m_tag(fw_mtag), .m_last(fw_ml)
    );

    // ================================================================ attention: one attn_head + kv_cache per channel
    logic [3:0]   at_mv, at_mr;
    logic [511:0] at_mo [NC];
    logic [4:0]   ocnt [NC];
    logic [2:0]   qcnt [NC];
    logic         alock;
    logic [1:0]   ach, abeat;

    for (genvar c = 0; c < NC; c++) begin : chan
        logic [511:0] qb [16];
        logic [1:0]   afeed, areq;
        logic [2:0]   fbeat;
        logic         ax_v, ax_r, aa_v, aa_r, ks_v, ks_r, ks_l, n_v, n_r;
        logic [511:0] ks_d;
        logic [15:0]  ks_s;

        assign ax_v = afeed < 2'd2 && qcnt[c] >= 3'(2 * 32'(afeed) + 2);
        assign aa_v = areq < afeed;
        assign n_v  = fw_mv && fw_mtag[7:4] == 4'b0001 && fw_mtag[2:1] == 2'(c);

        attn_head #(.G(2), .HD(HD), .KW(8), .VW(8), .PL(PL)) u_attn (
            .clk, .rst_n, .x_valid(ax_v), .x_ready(ax_r), .x_q(qb[{afeed[0], fbeat}]),
            .s_valid(ks_v), .s_ready(ks_r), .s_data(ks_d), .s_scale(ks_s), .s_last(ks_l),
            .m_valid(at_mv[c]), .m_ready(at_mr[c]), .m_o(at_mo[c])
        );

        kv_cache #(.AW(AW), .HPC(HPC), .NL(NL), .PMAX(PMAX), .BASE(KVBASE), .LW(LW), .PW(PW)) u_kv (
            .clk, .rst_n, .l_start(acc_layer), .layer(lay), .pos(pos),
            .n_valid(n_v), .n_ready(n_r), .n_data(fw_md), .n_scale(fw_ms), .n_head(fw_mtag[0]), .n_isv(fw_mtag[3]),
            .n_w(fwc[0]),
            .a_valid(aa_v), .a_ready(aa_r), .a_head(areq[0]),
            .s_valid(ks_v), .s_ready(ks_r), .s_data(ks_d), .s_scale(ks_s), .s_last(ks_l),
            .rq_valid(kq_valid[c]), .rq_ready(kq_ready[c]), .rq_addr(kq_addr[c*AW +: AW]), .rq_len(kq_len[c*16 +: 16]),
            .rd_valid(kd_valid[c]), .rd_ready(kd_ready[c]), .rd_data(kd_data[c*512 +: 512]),
            .wr_valid(kw_valid[c]), .wr_ready(kw_ready[c]), .wr_addr(kw_addr[c*AW +: AW]),
            .wr_data(kw_data[c*512 +: 512]), .wr_strb(kw_strb[c*64 +: 64]), .idle(kv_idle[c])
        );

        always_ff @(posedge clk) begin
            if (fw_mv && fw_mtag[7:4] == 4'b0000 && fw_mtag[3:2] == 2'(c)) qb[{fw_mtag[1:0], fwc}] <= fw_md;
            if (acc_layer || !rst_n) begin
                afeed <= '0;
                areq  <= '0;
                fbeat <= '0;
            end else begin
                if (ax_v && ax_r) begin
                    fbeat <= fbeat + 3'd1;
                    if (fbeat == 3'd7) afeed <= afeed + 2'd1;
                end
                if (aa_v && aa_r) areq <= areq + 2'd1;
            end
        end
        assign at_mr[c] = at_r && alock && ach == 2'(c);
        wire unused_n = &{1'b0, n_r};       // kv_cache always takes the new token's words
    end

    assign at_v  = alock && at_mv[ach];
    assign at_d  = at_mo[ach];
    assign at_qh = {ach, ocnt[ach][3:2]};

    // ================================================================ sequencing and buffer writes
    always_ff @(posedge clk) begin
        // buffer writes
        if (st == S_LOAD && x_valid) hbuf[lc] <= x_data;
        else if (e0_mv)              hbuf[hwc[5:0]] <= e0_y;
        if (rn_mv && !rms2f)         xbuf[xwr[5:0]] <= rn_y;
        if (fw_mv && fw_mtag[7:4] == 4'b0010) obuf[{fw_mtag[3:0], fwc}] <= fw_md;
        if (oc_v && ph_g)            gbuf[8'(ob - 10'd192)] <= oc_d;
        if (e1_mv)                   mbuf[mwr] <= e1_y;

        if (!rst_n) begin
            st      <= S_IDLE;
            hr_step <= 3'd7;
            jx      <= 3'd7;
            so_pend <= 1'b0;
            alock   <= 1'b0;
            fwc     <= '0;
            done    <= 1'b0;
            rms2f   <= 1'b0;
        end else begin
            done <= 1'b0;
            if (acc_cmd) begin
                lay <= c_layer;
                pos <= c_pos;
                lc  <= '0;
                fcnt <= '0;
                case (c_op)
                    OP_LAYER: begin
                        st      <= c_load ? S_LOAD : S_RUN;
                        hr_step <= 3'd0;
                        jx      <= 3'd0;
                        so_pend <= 1'b1;
                        rms2f   <= 1'b0;
                    end
                    OP_FINAL: begin
                        st      <= S_OUT;
                        hr_step <= 3'd5;
                        rms2f   <= 1'b1;
                    end
                    default: begin                       // DUMP
                        st      <= S_OUT;
                        hr_step <= 3'd6;
                        rms2f   <= 1'b0;
                    end
                endcase
                xwr <= '0; owr <= '0; mwr <= '0; hwc <= '0; ob <= '0; rph <= '0; fb <= '0;
                gr_started <= 1'b0;
                for (int c = 0; c < NC; c++) begin
                    ocnt[c] <= '0;
                    qcnt[c] <= '0;
                end
            end
            if (st == S_LOAD && x_valid) begin
                lc <= lc + 6'd1;
                if (lc == 6'd63) st <= S_RUN;
            end
            // readers
            if (hr_go && hr_sr) begin
                hr_step <= (hr_step >= 3'd4) ? 3'd7 : hr_step + 3'd1;
                hdest   <= (hr_step == 3'd1 || hr_step == 3'd3) ? D_SKIP : (hr_step == 3'd6) ? D_RAW : D_RMS;
                hnwb    <= (hr_step == 3'd5) ? NWA'(NL * 128) : NWA'(32'(lay) * 128 + ((hr_step == 3'd2) ? 64 : 0));
            end
            if (xs_go && xs_sr) jx <= (jx == 3'd6) ? 3'd7 : jx + 3'd1;
            if (so_go && so_sr) so_pend <= 1'b0;
            if (gr_go && gr_sr) gr_started <= 1'b1;
            // counters
            if (rn_mv && !rms2f)       xwr <= xwr + 8'd1;
            if (e0_mv)                 hwc <= hwc + 8'd1;
            if (e1_mv)                 mwr <= mwr + 8'd1;
            if (oc_v && oc_r)          ob  <= ob + 10'd1;
            if (rp_sv && rp_sr)        rph <= rph + 8'd1;
            if (fw_sv && fw_sr)        fb  <= fb + 8'd1;
            if (fw_mv) begin
                fwc <= fw_ml ? 2'd0 : fwc + 2'd1;
                if (fw_mtag[7:4] == 4'b0010) owr <= owr + 7'd1;
                if (fw_ml && fw_mtag[7:4] == 4'b0000) qcnt[fw_mtag[3:2]] <= qcnt[fw_mtag[3:2]] + 3'd1;
            end
            // attention output arbiter: lock a channel for one head (4 beats)
            if (!alock) begin
                for (int c = NC - 1; c >= 0; c--)
                    if (at_mv[c]) begin
                        alock <= 1'b1;
                        ach   <= 2'(c);
                        abeat <= '0;
                    end
            end else if (at_v && at_r) begin
                ocnt[ach] <= ocnt[ach] + 5'd1;
                abeat     <= abeat + 2'd1;
                if (abeat == 2'd3) alock <= 1'b0;
            end
            // f port and completion
            if (f_valid && f_ready) begin
                fcnt <= fcnt + 7'd1;
                if (fcnt == 7'd63) begin
                    st   <= S_IDLE;
                    done <= 1'b1;
                end
            end
            if (st == S_RUN && h2_done && &kv_idle) begin
                st   <= S_IDLE;
                done <= 1'b1;
            end
        end
    end

    assign f_valid = (st == S_OUT) && (rms2f ? rn_mv : (hr_v && hdest == D_RAW));
    assign f_data  = rms2f ? rn_y : hr_d[511:0];

    always_ff @(posedge clk) begin
        if (st == S_RUN && oc_v && ob >= 10'd640) $error("decoder_layer: more than 640 output beats");
        if (fw_mv && fw_mtag[7:4] == 4'b0000 && qcnt[fw_mtag[3:2]] > 3'd4) $error("decoder_layer: q head overflow");
    end
    wire unused_ok = &{1'b0, hr_l, xs_l, so_l, gr_l, fw_mkv};
endmodule
