"""Shared cocotb helpers: golden-model paths, clock/reset, valid/ready driver and monitor that log transfer cycles.

Timing convention: a transfer "happens in cycle c" when valid && ready are both high during cycle c (it is
captured at the edge that ends c). drive()/collect() append that c to `times`, so
  output cycle - input cycle == the unit's documented latency, and consecutive input cycles mean II = 1.
"""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge
from cocotb.utils import get_sim_time

REPO = Path(__file__).resolve().parents[3]
GOLDEN = REPO / "hw" / "golden"
DATA = GOLDEN / "data" / "qwen3-1.7b-nq-1.0"
BIG = Path(os.environ.get("HW_BIG_DATA", "/mnt/c/Users/konst/nq_runs/hw_data"))   # lm_head arrays (outside OneDrive)
sys.path.insert(0, str(GOLDEN))
PERIOD_NS = 10


def cycle():
    return int(round(get_sim_time(units="ns") / PERIOD_NS))


async def start(dut, low=("s_valid", "m_ready")):
    """Start the clock and apply a 3-cycle reset (call at the start of every test). `low`: handshakes held at 0."""
    cocotb.start_soon(Clock(dut.clk, PERIOD_NS, units="ns").start())
    dut.rst_n.value = 0
    for s in low:
        getattr(dut, s).value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def drive(dut, beats, p_valid=1.0, rng=None, times=None, valid="s_valid", ready="s_ready"):
    """Send beats (dicts {port: non-negative int}) with valid gaps of probability 1 - p_valid."""
    rng = rng or random.Random(1)
    v_sig, r_sig = getattr(dut, valid), getattr(dut, ready)
    for b in beats:
        while rng.random() >= p_valid:
            v_sig.value = 0
            await RisingEdge(dut.clk)
        for k, v in b.items():
            getattr(dut, k).value = v
        v_sig.value = 1
        while True:
            await ReadOnly()
            rdy, c = int(r_sig.value), cycle()
            await RisingEdge(dut.clk)
            if rdy:
                if times is not None:
                    times.append(c)
                break
    v_sig.value = 0


async def collect(dut, n, read, p_ready=1.0, rng=None, times=None, valid="m_valid", ready="m_ready"):
    """Receive n output transfers, m_ready high with probability p_ready per cycle; read(dut) decodes one."""
    rng = rng or random.Random(2)
    v_sig, r_sig = getattr(dut, valid), getattr(dut, ready)
    out = []
    while len(out) < n:
        r = rng.random() < p_ready
        r_sig.value = int(r)
        await ReadOnly()
        if r and int(v_sig.value):
            out.append(read(dut))
            if times is not None:
                times.append(cycle())
        await RisingEdge(dut.clk)
    r_sig.value = 0
    return out


def first_mismatch(got, exp):
    for i, (g, e) in enumerate(zip(got, exp)):
        if g != e:
            return f"item {i}: got {g}, expected {e}"
    return None if len(got) == len(exp) else f"length {len(got)} != {len(exp)}"
