#!/usr/bin/env bash
# The whole accelerator (RTL, all layers) answers a prompt with the real quantized weights, in Verilator:
#   ./run.sh <checkpoint.pt> ["prompt"]        default prompt: The capital of France is
# The first run makes a small Python environment and compiles the simulator.
set -e
here=$(cd "$(dirname "$0")" && pwd)
work=${PARIS_WORK:-$HOME/hwbuild/paris}
mkdir -p "$work"
if [ ! -f "$work/venv/ok" ]; then
    echo "First run: installing the Python packages (numpy, tokenizers, matplotlib) in $work/venv"
    python3 -m venv "$work/venv"
    "$work/venv/bin/pip" install -q numpy==2.5.5 tokenizers==0.22.2 matplotlib==3.11.2
    touch "$work/venv/ok"
fi
PARIS_WORK=$work exec "$work/venv/bin/python" "$here/paris.py" "$@"
