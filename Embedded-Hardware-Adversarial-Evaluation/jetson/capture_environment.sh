#!/usr/bin/env bash
set -euo pipefail
out=${1:?Specify a new output directory}
mkdir -p "$out"
{ date -u; uname -a; cat /proc/device-tree/model; echo; cat /etc/nv_tegra_release; python --version; python -m pip show numpy onnxruntime-gpu; dpkg-query -W '*nvinfer*' 'cuda-cudart-*' 'libcudnn*' || true; } > "$out/software.txt" 2>&1
sudo nvpmodel -q --verbose > "$out/power_mode.txt" 2>&1
sudo jetson_clocks --show > "$out/clocks.txt" 2>&1
