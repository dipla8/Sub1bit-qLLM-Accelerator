"""Toolchain smoke test: random signed adds through smoke_add (latency 1)."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge


@cocotb.test()
async def random_adds(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    dut.s_valid.value = 0
    dut.a.value = 0
    dut.b.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1

    expected = None
    for _ in range(500):
        await FallingEdge(dut.clk)
        if expected is not None:  # result of the inputs driven one cycle earlier
            assert dut.m_valid.value == 1
            got = dut.sum.value.signed_integer
            assert got == expected, f"sum {got} != {expected}"
        a, b = random.randint(-128, 127), random.randint(-128, 127)
        dut.a.value, dut.b.value, dut.s_valid.value = a, b, 1
        expected = a + b
