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
// Latency: the first output beat of a word is on m_* 6 cycles after the word is accepted (when so_* is valid).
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
    logic                 v1, v2, v3, v4;
    logic [OL-1:0]        sg1, sg2, sg3;
    logic [YW-1:0]        ay1 [OL];
    logic [7:0]           ms1 [OL];
    logic signed [EW-1:0] e1 [OL], e2 [OL], e3 [OL];
    logic [MW-1:0]        mag2 [OL], mag3 [OL];
    logic [NLW-1:0]       n3 [OL];
    logic [OL*16-1:0]     out4;

    for (genvar i = 0; i < OL; i++) begin : ln
        logic signed [YW-1:0] y;
        logic [15:0]          so;
        assign y  = yreg[(32'(c) * OL + i) * YW +: YW];
        assign so = so_data[i*16 +: 16];

        // stage 4: round to 8 significant bits and pack
        logic signed [EW-1:0] sh, ef;
        logic [MW-1:0]        fl, rem, half, m0;
        logic [8:0]           m;
        logic                 carry;
        always_comb begin
            sh = EW'(n3[i]) - EW'(8);
            fl = '0; rem = '0; half = '0; m0 = '0;
            if (sh <= 0) begin
                m0 = mag3[i] << (-sh);
            end else begin
                fl   = mag3[i] >> sh;
                rem  = mag3[i] & ((MW'(1) << sh) - MW'(1));
                half = MW'(1) << (sh - EW'(1));
                m0   = fl + MW'((rem > half) || (rem == half && fl[0]));
            end
            m     = m0[8:0];
            carry = m[8];
            if (carry) m = m >> 1;
            ef    = sh + EW'(carry) + e3[i] + EW'(134);
        end
        wire unused_hi = &{1'b0, ef[EW-1:8], m0[MW-1:9]};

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
            out4[i*16 +: 16] <= (mag3[i] == '0) ? 16'd0 : {sg3[i], ef[7:0], m[6:0]};
        end
    end

    assign fifo_wr = v4;
    sync_fifo #(.W(OL * 16), .DEPTH(FD)) u_fifo (
        .clk, .rst_n,
        .s_valid(fifo_wr), .s_ready(fifo_rdy), .s_data(out4),
        .m_valid, .m_ready, .m_data(m_out), .count(fifo_cnt)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            yvalid   <= 1'b0;
            c        <= '0;
            {v1, v2, v3, v4} <= '0;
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
            {v1, v2, v3, v4} <= {issue, v1, v2, v3};
            inflight <= inflight + CW'(issue) - CW'(fifo_wr);
        end
    end

    always_ff @(posedge clk) if (fifo_wr && !fifo_rdy) $error("out_conv: output FIFO overflow");
endmodule
