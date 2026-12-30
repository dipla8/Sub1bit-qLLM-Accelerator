"""G4: weight packer / unpacker for one low-rank sign linear (one slice = one contiguous rank range of Rs ranks).

Stream layout (read by rtl/lowrank_slice.sv):
  * 512-bit words; bit i of a word = element i (LSB = lowest index); sign bit 1 = -1, 0 = +1.
  * First V by rows: Rs rows of IN/512 words. Then U, also by rows: OUT/16 steps of C = ceil(Rs/32) words. Step b
    holds outputs 16b .. 16b+15, one per group of 32 bits; word c of the step holds their ranks 32c .. 32c+31
    (bit 32g+i = U[16b+g, 32c+i]).
  * U rows are padded with +1 to a multiple of 32 ranks (the hardware adds 0 there). V needs no padding: IN is a multiple
    of 512 for every Qwen3 shape. A layer of Qwen3-1.7B takes 24,224 words per slice with 4 slices, 1.2% of it padding.

Words are numpy uint8 arrays of shape (n_words, 64), byte j bit b = element 8j+b (little-endian),
which is also what int.from_bytes(word, "little") turns into the RTL's 512-bit vector.

Self-test: python hw/golden/packer.py [data_dir]   (round trip on random + real layers, word counts)
"""
import json
import os
import sys

import numpy as np

WORD_BITS = 512
WORD_BYTES = WORD_BITS // 8
GL = 32                      # ranks per group of a U word
NG = WORD_BITS // GL         # outputs per U step


def _bits(signs):
    """±1 matrix (rows, n) -> packed sign bits (rows, n/8), 1 = -1, little-endian bit order."""
    signs = np.asarray(signs)
    assert np.all((signs == 1) | (signs == -1)), "signs must be ±1"
    return np.packbits(signs == -1, axis=1, bitorder="little")


def n_words(IN, OUT, Rs):
    """Words of one linear in one slice's stream."""
    return Rs * IN // WORD_BITS + OUT // NG * -(-Rs // GL)


def pack_linear(V, U, ranks=None):
    """V (R, IN) ±1, U (OUT, R) ±1 -> word stream (n_words, 64) uint8 for the rank range `ranks` (default all)."""
    R, IN = V.shape
    OUT = U.shape[0]
    assert U.shape[1] == R and IN % WORD_BITS == 0 and OUT % WORD_BITS == 0, (IN, OUT)
    ranks = np.arange(R) if ranks is None else np.asarray(ranks)
    Rs, C = len(ranks), -(-len(ranks) // GL)
    up = np.ones((OUT, C * GL), np.int8)
    up[:, :Rs] = U[:, ranks]
    ub = _bits(up).reshape(OUT // NG, NG, C, GL // 8).transpose(0, 2, 1, 3)     # step, word, group, bytes
    return np.concatenate([_bits(V[ranks]).reshape(-1, WORD_BYTES), ub.reshape(-1, WORD_BYTES)])


def unpack_linear(words, IN, OUT, Rs):
    """Inverse of pack_linear: words -> V (Rs, IN) ±1 int8, U (OUT, Rs) ±1 int8."""
    words = np.asarray(words, np.uint8).reshape(-1, WORD_BYTES)
    assert len(words) == n_words(IN, OUT, Rs)
    signs = lambda b: 1 - 2 * np.unpackbits(b, axis=1, bitorder="little").astype(np.int8)  # noqa: E731
    nv, C = Rs * IN // WORD_BITS, -(-Rs // GL)
    ub = words[nv:].reshape(OUT // NG, C, NG, GL // 8).transpose(0, 2, 1, 3).reshape(OUT, C * GL // 8)
    return signs(words[:nv].reshape(Rs, IN // 8)), np.ascontiguousarray(signs(ub)[:, :Rs])


def slice_ranges(R, n_slices=4):
    """Contiguous rank split over the slices (sizes differ by at most 1)."""
    return [np.arange((R * i) // n_slices, (R * (i + 1)) // n_slices) for i in range(n_slices)]


# ---------------------------------------------------------------- helpers for cocotb
def word_to_int(word):
    return int.from_bytes(np.asarray(word, np.uint8).tobytes(), "little")


def signs_to_int(signs):
    """One ±1 vector (length multiple of 8) -> integer with bit i = 1 where signs[i] == -1."""
    return int.from_bytes(np.packbits(np.asarray(signs) == -1, bitorder="little").tobytes(), "little")


def lanes_to_int(vals, width):
    """Signed integers -> one packed vector, lane i at bits [i*width, (i+1)*width), two's complement."""
    mask = (1 << width) - 1
    out = 0
    for i, v in enumerate(np.asarray(vals).tolist()):
        assert -(1 << (width - 1)) <= v < (1 << (width - 1)), f"lane {i} = {v} does not fit in {width} bits"
        out |= (v & mask) << (i * width)
    return out


def ulanes_to_int(vals, width):
    """Unsigned integers -> one packed vector, lane i at bits [i*width, (i+1)*width)."""
    out = 0
    for i, v in enumerate(np.asarray(vals).tolist()):
        assert 0 <= v < (1 << width), f"lane {i} = {v} does not fit in {width} unsigned bits"
        out |= v << (i * width)
    return out


def int_to_lanes(x, width, n):
    """Inverse of lanes_to_int."""
    mask, sign = (1 << width) - 1, 1 << (width - 1)
    return [(((x >> (i * width)) & mask) ^ sign) - sign for i in range(n)]


# ---------------------------------------------------------------- self-test
def _selftest(data_dir=None):
    rng = np.random.default_rng(0)
    for IN, OUT, R in [(512, 512, 1), (2048, 1024, 37), (6144, 2048, 9), (2560, 9728, 5)]:
        V = rng.choice(np.array([-1, 1], np.int8), (R, IN))
        U = rng.choice(np.array([-1, 1], np.int8), (OUT, R))
        w = pack_linear(V, U)
        V2, U2 = unpack_linear(w, IN, OUT, R)
        assert np.array_equal(V, V2) and np.array_equal(U, U2)
        assert n_words(IN, OUT, R) == w.shape[0]
        # bit convention: element 0 of V row 0 is bit 0 of word 0
        assert (w[0, 0] & 1) == (V[0, 0] == -1)
        assert signs_to_int(V[0, :512]) == word_to_int(w[0])
    vals = [-32767, 32767, 0, -1, 5]
    assert int_to_lanes(lanes_to_int(vals, 16), 16, 5) == vals
    print("random round trips OK")
    if data_dir:
        meta = json.load(open(os.path.join(data_dir, "meta.json")))
        for L in meta["layers"].values():
            d = np.load(os.path.join(data_dir, L["file"]))
            V, U = d["V"], d["U"]
            R = V.shape[0]
            total = 0
            for rs in slice_ranges(R):
                w = pack_linear(V, U, rs)
                V2, U2 = unpack_linear(w, L["in"], L["out"], len(rs))
                assert np.array_equal(V2, V[rs]) and np.array_equal(U2, U[:, rs])
                total += w.shape[0]
            print(f"{L['file']:18s} R {R} -> 4 slices {[len(r) for r in slice_ranges(R)]}, "
                  f"{total} words = {total * 64 / 2**20:.2f} MiB, round trip OK")


if __name__ == "__main__":
    _selftest(sys.argv[1] if len(sys.argv) > 1 else None)
