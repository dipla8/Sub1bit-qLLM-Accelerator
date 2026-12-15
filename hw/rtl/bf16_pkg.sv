// Shared bf16 helpers of the layer units (L1 rmsnorm, L2 rope, L3 fwht, L5 ew_bf16). Bit-exact with
// hw/golden/layer_golden.py (fields_ftz, round_bf16, sum2).
//   * a bf16 input is (-1)^s * M * 2^E with M the 8-bit significand; subnormals are flushed to zero (M = 0)
//   * rnd_bf16: one round-to-nearest-even to bf16; 0 -> +0; flush to +0 below the normal range, saturate to
//     +-max finite above it
//   * sum2: the exact sum of two signed products (16-bit magnitudes, any exponents) rounded once: the smaller
//     operand is aligned to SW bits below the larger one and anything shifted out further only sets a sticky LSB,
//     which rounds like the exact sum (the result keeps >= SW-6 bits above the sticky; see layer_golden.sum2)
package bf16_pkg;
    localparam int MAGW = 48;     // widest magnitude rounded (rmsnorm and silu_mul use 41 bits)
    localparam int XEW  = 14;     // signed exponent width inside the units
    localparam int SW   = 20;     // sum2: bits kept below the larger operand

    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [7:0] sig_ftz(input logic [15:0] b);
        return (b[14:7] == 8'd0) ? 8'd0 : {1'b1, b[6:0]};
    endfunction

    function automatic logic signed [XEW-1:0] expo(input logic [15:0] b);
        return XEW'($signed({1'b0, b[14:7]})) - XEW'(134);
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    function automatic logic [5:0] bitlen(input logic [MAGW-1:0] v);
        logic [5:0] n = '0;
        for (int i = 0; i < MAGW; i++) if (v[i]) n = 6'(i + 1);
        return n;
    endfunction

    function automatic logic [15:0] rnd_bf16(input logic s, input logic [MAGW-1:0] mag, input logic signed [XEW-1:0] e);
        logic signed [XEW-1:0] sh, ef;
        logic [MAGW-1:0]       fl, rem, half;
        logic [8:0]            m;
        logic                  carry;
        sh = XEW'(bitlen(mag)) - XEW'(8);
        fl = '0; rem = '0; half = '0;
        if (sh <= 0) begin
            m = 9'(mag << 6'(-sh));
        end else begin
            fl   = mag >> 6'(sh);
            rem  = mag & ((MAGW'(1) << 6'(sh)) - MAGW'(1));
            half = MAGW'(1) << 6'(sh - XEW'(1));
            m    = 9'(fl + MAGW'((rem > half) || (rem == half && fl[0])));
        end
        carry = m[8];
        if (carry) m = m >> 1;
        ef = sh + XEW'(carry) + e + XEW'(134);
        if (mag == '0 || ef <= 0) return 16'd0;
        if (ef >= XEW'(255)) return {s, 15'h7F7F};
        return {s, ef[7:0], m[6:0]};
    endfunction

    function automatic logic [15:0] sum2(input logic s1, input logic [15:0] p1, input logic signed [XEW-1:0] e1,
                                         input logic s2, input logic [15:0] p2, input logic signed [XEW-1:0] e2);
        logic                  swp, sh, sl, stk;
        logic [15:0]           ph, pl;
        logic signed [XEW-1:0] eh, el, d;
        logic [SW+15:0]        a, b;
        logic signed [SW+17:0] res;
        logic [SW+17:0]        ares;
        swp = (p1 == 16'd0) || (p2 != 16'd0 && e2 > e1);
        sh  = swp ? s2 : s1;
        ph  = swp ? p2 : p1;
        eh  = swp ? e2 : e1;
        sl  = swp ? s1 : s2;
        pl  = swp ? p1 : p2;
        el  = swp ? e1 : e2;
        d   = (pl == 16'd0) ? '0 : eh - el;
        a   = (SW+16)'(ph) << SW;
        stk = 1'b0;
        if (d <= XEW'(SW)) begin
            b = (SW+16)'(pl) << 6'(XEW'(SW) - d);
        end else if (d - XEW'(SW) >= XEW'(16)) begin
            b   = '0;
            stk = pl != 16'd0;
        end else begin
            b   = (SW+16)'(pl) >> 5'(d - XEW'(SW));
            stk = (pl & ((16'd1 << 5'(d - XEW'(SW))) - 16'd1)) != 16'd0;
        end
        b[0] = b[0] | stk;
        res  = (sh ? -(SW+18)'(a) : (SW+18)'(a)) + (sl ? -(SW+18)'(b) : (SW+18)'(b));
        ares = res[SW+17] ? -res : res;
        return rnd_bf16(res[SW+17], MAGW'(ares), eh - XEW'(SW));
    endfunction
endpackage
