// Simulation driver of tb/paris (started by paris.py). Holds the NCH memory channels (weights, lm_head and embedding are
// memory-mapped files, the KV cache is plain memory), loads the parameter memories, runs the prompt, and reports on
// stdout, one line per event:
//   L pos layer cycle bad      a layer finished; bad = words that differ from the software model (0 = identical)
//   C cycle                    still running (every 50,000 cycles)
//   K id                       the lm_head has chosen, the token is not out yet: pick.txt is written; the simulation
//                              waits for a line on stdin
//   G id cycle last            the token is out
//   E code cycle               finished (0 = ok, 2 = stopped at the first wrong layer, 3 = no progress)
// args: dir plen max_new eos keep_going id0 id1 ...
#include "Vparis_tb.h"
#include "Vparis_tb__Dpi.h"
#include "verilated.h"
#include "cfg.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>
typedef unsigned char u8;
static const long PB = AUXBASE, NVC = (NV + NCH - 1) / NCH, RB = PB + NVC * 16 + (NVC + 63) / 64, TB = RB + NVC * 33;
static const long KVW = (long)NL * 2 * (PMAX / 16 * 65);
struct File { const u8* p; long n; };
static std::string dir;
static File mapf(const char* name) {
    std::string f = dir + "/" + name;
    int fd = open(f.c_str(), O_RDONLY);
    struct stat s;
    if (fd < 0 || fstat(fd, &s)) { perror(f.c_str()); exit(1); }
    void* p = mmap(nullptr, s.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror(f.c_str()); exit(1); }
    return {(const u8*)p, s.st_size};
}
static File npy(const char* name) {                       // numpy file: skip its header
    File f = mapf(name);
    long h = 10 + f.p[8] + 256 * f.p[9];
    return {f.p + h, f.n - h};
}
static File W[NCH], A, W4, SB, W8, EMB, ROPE, GOLD, PAR;
static u8* KV[NCH];
static long bad_reads = 0, wrong = 0, cyc = 0, last_event = 0, plen;
static int lbad = 0, ez = 0;
struct Cand { int c, idx, e; long long pm; };
static std::vector<Cand> cands;

extern "C" {
void memrd(int ch, int a, int, svBitVecVal* d) {
    u8* o = (u8*)d;
    memset(o, 0, 64);
    if (a < (long)NL * WPL) memcpy(o, W[ch].p + 64L * a, 64);
    else if (a >= KVBASE && a < KVBASE + KVW) memcpy(o, KV[ch] + 64L * (a - KVBASE), 64);
    else if (a >= PB && a < RB) {                          // int4 groups: [64 scales][64 rows x 16 words]
        long g = (a - PB) / 1025, w = (a - PB) % 1025;
        if (!w) { for (int b = 0; b < 64; b++) { long r = ch + NCH * (64 * g + b); if (r < NV) o[b] = A.p[r]; } }
        else { long r = ch + NCH * (64 * g + (w - 1) / 16); if (r < NV) memcpy(o, W4.p + r * 1024 + 64 * ((w - 1) % 16), 64); }
    } else if (a >= RB && a < TB) {                        // int8 rows: [bf16 scale][32 words]
        long r = ch + NCH * ((a - RB) / 33), w = (a - RB) % 33;
        if (r < NV) { if (!w) memcpy(o, SB.p + 2 * r, 2); else memcpy(o, W8.p + r * 2048 + 64 * (w - 1), 64); }
    } else if (ch == 0 && a >= TB && a < TB + 64L * NV) memcpy(o, EMB.p + 64L * (a - TB), 64);
    else if (ch == 1 && a >= TB && a < TB + 4L * PMAX) memcpy(o, ROPE.p + 64L * (a - TB), 64);
}
void memwr(int ch, int a, const svBitVecVal* d, const svBitVecVal* s) {
    if (a < KVBASE || a >= KVBASE + KVW) { fprintf(stderr, "write outside the KV cache: channel %d word %d\n", ch, a); exit(1); }
    u8* m = KV[ch] + 64L * (a - KVBASE);
    for (int b = 0; b < 64; b++) if (s[b / 32] >> (b % 32) & 1) m[b] = ((const u8*)d)[b];
}
void layer_word(int pos, int lay, int i, const svBitVecVal* d) {
    long off = (((long)pos * NL + lay) * 64 + i) * 64;
    if (off + 64 > GOLD.n || memcmp(GOLD.p + off, d, 64)) lbad++;
    if (i == 63) { printf("L %d %d %ld %d\n", pos, lay, cyc, lbad); fflush(stdout); wrong += lbad > 0; lbad = 0; last_event = cyc; }
}
void cand(int c, int idx, long long pm, int e) { cands.push_back({c, idx, e, pm}); }
void lm_ez(int e) { ez = e; cands.clear(); }
}

int main(int argc, char** argv) {
    if (argc < 7) return 1;
    dir = argv[1];
    plen = atol(argv[2]);
    long max_new = atol(argv[3]), eos = atol(argv[4]);
    bool keep = atoi(argv[5]) != 0;
    std::vector<int> ids;
    for (int i = 6; i < argc; i++) ids.push_back(atoi(argv[i]));
    for (int c = 0; c < NCH; c++) {
        W[c] = mapf(("weights" + std::to_string(c) + ".bin").c_str());
        if (W[c].n != 64L * NL * WPL) { fprintf(stderr, "weights%d.bin has the wrong size\n", c); return 1; }
        KV[c] = (u8*)malloc(64 * KVW);
        memset(KV[c], 0xA5, 64 * KVW);                     // garbage: a read of an entry never written shows up
    }
    W4 = mapf("w4.bin"); A = mapf("a.bin"); SB = mapf("sbits.bin"); ROPE = mapf("rope.bin"); GOLD = mapf("gold.bin");
    PAR = mapf("params.bin"); EMB = npy("lm_head_bf16bits.npy"); W8 = npy("lm_head_v4b_w8.npy");
    long np = PAR.n / 68;

    static VerilatedContext ctx;
    static Vparis_tb t(&ctx);
    t.rst_n = t.ws_run = t.start = t.p_valid = t.pw_valid = 0;
    t.plen = plen; t.max_new = max_new; t.eos = eos;
    const long RST = 8, GO = RST + np + 4;
    long pi = 0, ngen = 0;
    int code = -1;
    while (code < 0) {
        t.clk = 0;
        t.rst_n = cyc >= RST;
        long k = cyc - RST - 1;
        t.pw_valid = k >= 0 && k < np;
        if (t.pw_valid) { unsigned a; memcpy(&a, PAR.p + 68 * k, 4); t.pw_addr = a; memcpy(&t.pw_data, PAR.p + 68 * k + 4, 64); }
        t.ws_run = cyc >= GO;
        t.start = cyc == GO;
        t.p_valid = cyc > GO && pi < plen;
        if (t.p_valid) t.p_id = ids[pi];
        t.eval();
        if (t.p_valid && t.p_ready) pi++;
        if (t.pick) {
            FILE* f = fopen((dir + "/pick.txt").c_str(), "w");
            fprintf(f, "cycle %ld\nid %d\nez %d\n", cyc, (int)t.pick_id, ez);
            for (int c = 0; c < NCH; c++) fprintf(f, "ddr %d %u %u %u %u\n", c, t.st_rd[3 * c], t.st_rd[3 * c + 1], t.st_rd[3 * c + 2], t.st_wr[c]);
            for (auto& x : cands) fprintf(f, "cand %d %d %lld %d\n", x.c, x.idx, x.pm, x.e);
            fclose(f);
            printf("K %d\n", (int)t.pick_id); fflush(stdout);
            int ch; while ((ch = getchar()) != '\n' && ch != EOF) {}
        }
        if (t.o_valid) {
            printf("G %d %ld %d\n", (int)t.o_id, cyc, (int)t.o_last); fflush(stdout);
            last_event = cyc; ngen++;
            if (t.o_last) code = wrong ? 2 : 0;
        }
        t.clk = 1;
        t.eval();
        if (++cyc % 50000 == 0) { printf("C %ld\n", cyc); fflush(stdout); }
        if (wrong && !keep) code = 2;
        if (cyc - last_event > 2000000) code = 3;
    }
    printf("E %d %ld\n", code, cyc); fflush(stdout);
    return code;
}
