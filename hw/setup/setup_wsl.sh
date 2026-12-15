#!/usr/bin/env bash
# One-time HDL toolchain setup inside WSL2 Ubuntu 24.04.
# Run from the Ubuntu terminal:
#   bash /mnt/c/Users/konst/OneDrive/Desktop/extreme_quant/hw/setup/setup_wsl.sh
# Installs: Verilator (apt), GTKWave, a Python venv ~/venvs/hw with cocotb 1.9.2 + numpy + pytest.
# Then runs the smoke test in hw/tb/smoke. Safe to re-run.
set -euo pipefail
REPO=/mnt/c/Users/konst/OneDrive/Desktop/extreme_quant

echo "== apt packages (asks for your Ubuntu password)"
sudo apt-get update
sudo apt-get install -y build-essential make git python3-venv python3-dev verilator gtkwave

echo "== Python venv: ~/venvs/hw"
[ -d ~/venvs/hw ] || python3 -m venv ~/venvs/hw
~/venvs/hw/bin/pip install --upgrade pip
# cocotb 2.x needs Verilator >= 5.036; Ubuntu 24.04 ships 5.020, so stay on 1.9.2.
~/venvs/hw/bin/pip install "cocotb==1.9.2" numpy pytest
mkdir -p ~/hwbuild   # simulator build output stays on the Linux filesystem (much faster than /mnt/c)

echo "== versions"
verilator --version
~/venvs/hw/bin/cocotb-config --version
~/venvs/hw/bin/python -c "import numpy; print('numpy', numpy.__version__)"

echo "== GPU inside WSL (needed later for the GPU baseline)"
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv || echo "nvidia-smi not available inside WSL"

echo "== smoke test (Verilator + cocotb)"
source ~/venvs/hw/bin/activate
make -C "$REPO/hw/tb/smoke"
echo "== setup done"
