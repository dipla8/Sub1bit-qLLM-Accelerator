// Shared bf16 helpers of the layer units (L1 rmsnorm, L2 rope, L3 fwht, L5 ew_bf16). Bit-exact with
// hw/golden/layer_golden.py (fields_ftz, round_bf16, sum2).
//   * a bf16 input is (-1)^s * M * 2^E with M the 8-bit significand; subnormals are flushed to zero (M = 0)
// The two functions are split into steps (rnd_a..c, sum_a..d): the units put a register after each one, since the whole
// function in one cycle is about three times too long for 300 MHz.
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

    // ---------------------------------------------------------------- rnd_bf16 in three steps, one register after each:
    //   y = rnd_c(rnd_b(rnd_a(s, mag, e))) = (-1)^s * mag * 2^e rounded
    typedef struct packed {
        logic                  s;
        logic [5:0]            n;     // bit length of mag
        logic [MAGW-1:0]       mag;
        logic signed [XEW-1:0] e;
    } rna_t;
    typedef struct packed {
        logic                  s, z;
        logic [7:0]            f;     // the 8 leading bits
        logic                  up;    // round-to-nearest-even adds one
        logic signed [XEW-1:0] e;     // biased exponent field before the carry
    } rnb_t;

    function automatic rna_t rnd_a(input logic s, input logic [MAGW-1:0] mag, input logic signed [XEW-1:0] e);
        rna_t o;
        o.s   = s;
        o.n   = bitlen(mag);
        o.mag = mag;
        o.e   = e;
        return o;
    endfunction

    function automatic rnb_t rnd_b(input rna_t i);
        rnb_t            o;
        logic [MAGW-1:0] nrm;
        nrm  = i.mag << (6'(MAGW) - i.n);               // leading one to the top bit
        o.s  = i.s;
        o.z  = i.n == '0;
        o.f  = nrm[MAGW-1 -: 8];
        o.up = nrm[MAGW-9] && (nrm[MAGW-8] || nrm[MAGW-10:0] != '0);
        o.e  = i.e + XEW'(i.n) + XEW'(134 - 8);
        return o;
    endfunction

    function automatic logic [15:0] rnd_c(input rnb_t i);
        logic signed [XEW-1:0] ef;
        logic [6:0]            m;
        m  = 7'(i.f + 8'(i.up));                        // a carry out of f leaves m = 0, as it must
        ef = i.e + XEW'(i.up && i.f == 8'hFF);
        if (i.z || ef <= 0) return 16'd0;
        if (ef >= XEW'(255)) return {i.s, 15'h7F7F};
        return {i.s, ef[7:0], m};
    endfunction

    // ---------------------------------------------------------------- sum2 in four steps + the rounding, one register
    // after each:  y = rnd_c(rnd_b(sum_r(sum_d(sum_c(sum_b(sum_a(s1, p1, e1, s2, p2, e2)))))))
    typedef struct packed {
        logic                  sh, sl;
        logic [15:0]           ph, pl;
        logic signed [XEW-1:0] eh, d;
    } sma_t;                          // ordered by exponent, d = the alignment distance
    typedef struct packed {
        logic                  sh, sl;
        logic [15:0]           ph;
        logic [SW+15:0]        b;
        logic signed [XEW-1:0] eh;
    } smb_t;                          // the smaller operand aligned, sticky in b[0]
    typedef struct packed {
        logic                  s;
        logic signed [SW+17:0] r;
        logic signed [XEW-1:0] e;
    } smc_t;                          // (-1)^s * r
    typedef struct packed {
        logic                  s;
        logic [SW+16:0]        mag;
        logic signed [XEW-1:0] e;
    } smd_t;

    function automatic sma_t sum_a(input logic s1, input logic [15:0] p1, input logic signed [XEW-1:0] e1,
                                   input logic s2, input logic [15:0] p2, input logic signed [XEW-1:0] e2);
        sma_t                  o;
        logic                  swp;
        logic signed [XEW-1:0] d12, d21;
        d12  = e1 - e2;
        d21  = e2 - e1;
        swp  = (p1 == 16'd0) || (p2 != 16'd0 && d12 < 0);
        o.sh = swp ? s2 : s1;
        o.ph = swp ? p2 : p1;
        o.eh = swp ? e2 : e1;
        o.sl = swp ? s1 : s2;
        o.pl = swp ? p1 : p2;
        o.d  = (p1 == 16'd0 || p2 == 16'd0) ? '0 : swp ? d21 : d12;
        return o;
    endfunction

    function automatic smb_t sum_b(input sma_t i);
        smb_t           o;
        logic [SW+31:0] x;
        logic [5:0]     d;
        d    = (i.d > XEW'(SW + 16)) ? 6'(SW + 16) : i.d[5:0];   // from SW + 16 on, everything is sticky
        x    = {i.pl, (SW+16)'(0)};
        x    = x >> d;
        o.sh = i.sh;
        o.sl = i.sl;
        o.ph = i.ph;
        o.eh = i.eh;
        o.b  = {x[SW+31:17], x[16] || x[15:0] != '0};
        return o;
    endfunction

    function automatic smc_t sum_c(input smb_t i);
        smc_t                  o;
        logic signed [SW+17:0] a, b;
        a   = {2'b00, i.ph, SW'(0)};
        b   = {2'b00, i.b};
        o.s = i.sh;
        o.r = (i.sh ^ i.sl) ? a - b : a + b;
        o.e = i.eh - XEW'(SW);
        return o;
    endfunction

    function automatic smd_t sum_d(input smc_t i);
        smd_t o;
        o.s   = i.s ^ i.r[SW+17];
        o.mag = i.r[SW+17] ? (SW+17)'(-i.r) : (SW+17)'(i.r);
        o.e   = i.e;
        return o;
    endfunction

    function automatic rna_t sum_r(input smd_t i);
        return rnd_a(i.s, MAGW'(i.mag), i.e);
    endfunction
endpackage
