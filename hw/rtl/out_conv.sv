// U3e out_conv: FINAL PLAN stage e. Bit-exact with lowrank_golden.stage_e (hw/golden/FORMATS.md).
//
//   out_j = bf16_RNE( s_post_j * y_j * 2^e_z ):  |y| * Ms is exact (YW + 8 bits), then a leading-one detect and
//   one round-to-nearest-even to 8 significant bits. Zero gives +0. Inputs must keep the result a normal bf16
//   (the golden model asserts this; real layers are 2^100 away from either limit).
//
// A y word (LANES lanes of YW-bit signed y, plus the linear's e_z) is held while it is converted OL lanes per
// beat; beat k of a word takes s_post beat k on so_* (OL bf16 values, one 512-bit word for OL = 32).
// The narrow datapath is deliberate: stage e runs once per output, so OL = 32 keeps it at 32 multipliers.
//
// Latency: the first output beat of a word is on m_* 7 cycles after the word is accepted (when so_* is valid).
// II = LANES/OL beats per word, plus 1 idle cycle between words (s_ready only rises once the word is drained).
module out_conv #(
    parameter int LANES = 512,
    parameter int YW    = 40,
    parameter int OL    = 32,
    parameter int EW    = 12
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  s_valid,
    output logic                  s_ready,
    input  logic [LANES*YW-1:0]   s_y,
    input  logic signed [EW-1:0]  s_ez,
    input  logic                  so_valid,
    output logic                  so_ready,
    input  logic [OL*16-1:0]      so_data,
    output logic                  m_valid,
    input  logic                  m_ready,
    output logic [OL*16-1:0]      m_out
);
    localparam int NBW = LANES / OL;          // beats per word
    localparam int CBW = (NBW > 1) ? $clog2(NBW) : 1;
    localparam int MW  = YW + 8;              // |y| * Ms
    localparam int NLW = $clog2(MW + 1);
    localparam int FD  = 8;
    localparam int CW  = $clog2(FD + 1);

    function automatic logic [NLW-1:0] bitlen(input logic [MW-1:0] v);
        logic [NLW-1:0] n = '0;
        for (int i = 0; i < MW; i++) if (v[i]) n = NLW'(i + 1);
        return n;
    endfunction

    logic [LANES*YW-1:0]  yreg;
    logic signed [EW-1:0] ezr;
    logic                 yvalid;
    logic [CBW-1:0]       c;
    logic [CW-1:0]        fifo_cnt, inflight;
    logic                 fifo_wr, fifo_rdy, issue;

    assign s_ready  = !yvalid;
    assign issue    = yvalid && so_valid && ((fifo_cnt + inflight) < CW'(FD));
    assign so_ready = issue;

    // stage 1: lane select, |y|, s_post decode
    logic                 v1, v2, v3, v4, v5;
    logic [OL-1:0]        sg1, sg2, sg3;
    logic [YW-1:0]        ay1 [OL];
    logic [7:0]           ms1 [OL];
    logic signed [EW-1:0] e1 [OL], e2 [OL], e3 [OL];
    logic [MW-1:0]        mag2 [OL], mag3 [OL];
    logic [NLW-1:0]       n3 [OL];
    logic [OL*16-1:0]     out5;

    for (genvar i = 0; i < OL; i++) begin : ln
        logic signed [YW-1:0] y;
        logic [15:0]          so;
        assign y  = yreg[(32'(c) * OL + i) * YW +: YW];
        assign so = so_data[i*16 +: 16];

        // stage 4: normalize (leading one to the top bit) and split into 8 significant bits + round-up decision;
        // stage 5: round to nearest even and pack
        logic [MW-1:0]        nrm;
        logic                 sg4, z4, up4;
        logic [7:0]           fl4;
        logic signed [EW-1:0] e4, ef;
        logic [8:0]           m;
        assign nrm = mag3[i] << (NLW'(MW) - n3[i]);
        assign m   = 9'(fl4) + 9'(up4);
        assign ef  = e4 + EW'(m[8]);
        wire unused_hi = &{1'b0, ef[EW-1:8]};

        always_ff @(posedge clk) begin
            sg1[i]  <= y[YW-1] ^ so[15];
            ay1[i]  <= y[YW-1] ? YW'(-y) : YW'(y);
            ms1[i]  <= {so[14:7] != 8'd0, so[6:0]};
            e1[i]   <= ezr + ((so[14:7] == 8'd0) ? EW'(1 - 134) : EW'($signed({1'b0, so[14:7]})) - EW'(134));
            sg2[i]  <= sg1[i];
            mag2[i] <= MW'(ay1[i]) * MW'(ms1[i]);
            e2[i]   <= e1[i];
            sg3[i]  <= sg2[i];
            mag3[i] <= mag2[i];
            n3[i]   <= bitlen(mag2[i]);
            e3[i]   <= e2[i];
            sg4     <= sg3[i];
            z4      <= n3[i] == '0;
            fl4     <= nrm[MW-1 -: 8];
            up4     <= nrm[MW-9] && (nrm[MW-8] || nrm[MW-10:0] != '0);
            e4      <= e3[i] + EW'(n3[i]) + EW'(134 - 8);
            out5[i*16 +: 16] <= z4 ? 16'd0 : {sg4, ef[7:0], m[8] ? m[7:1] : m[6:0]};
        end
    end

    assign fifo_wr = v5;
    sync_fifo #(.W(OL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n,
        .s_valid(fifo_wr), .s_ready(fifo_rdy), .s_data(out5),
        .m_valid, .m_ready, .m_data(m_out), .count(fifo_cnt)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            yvalid   <= 1'b0;
            c        <= '0;
            {v1, v2, v3, v4, v5} <= '0;
            inflight <= '0;
        end else begin
            if (s_valid && s_ready) begin
                yreg   <= s_y;
                ezr    <= s_ez;
                yvalid <= 1'b1;
                c      <= '0;
            end else if (issue) begin
                c <= (c == CBW'(NBW - 1)) ? '0 : c + CBW'(1);
                if (c == CBW'(NBW - 1)) yvalid <= 1'b0;
            end
            {v1, v2, v3, v4, v5} <= {issue, v1, v2, v3, v4};
            inflight <= inflight + CW'(issue) - CW'(fifo_wr);
        end
    end

    always_ff @(posedge clk) if (fifo_wr && !fifo_rdy) $error("out_conv: output FIFO overflow");
endmodule
