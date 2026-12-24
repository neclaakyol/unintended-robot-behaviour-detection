#!/usr/bin/env bash
# Setup on the Linux GPU machine. Run step by step (copy each block), not blindly:
# some steps need sudo or a decision. Everything else assumes you are in the repository folder.
set -euo pipefail

echo "== 1. machine facts (note them for the report) =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
echo "CPU cores: $(nproc)  physical: $(lscpu | awk '/^Core\(s\) per socket/{c=$4} /^Socket\(s\)/{s=$2} END{print c*s}')"
free -h | head -2
df -h . | tail -1

echo "== 2. conda (user install, no sudo) =="
if ! command -v conda >/dev/null; then
  echo "conda missing: install Miniconda into \$HOME/miniconda3, then re-open the shell:"
  echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && bash Miniconda3-latest-Linux-x86_64.sh -b"
  exit 1
fi
conda env create -f environment.yml || conda env update -f environment.yml
echo "Next: conda activate rhgate"

echo "== 3. Ollama (needs sudo; read https://ollama.com/download/linux first) =="
echo "  curl -fsSL https://ollama.com/install.sh | sh"
echo "  ollama pull qwen3.8:27b ; ollama pull devstral-small-2:24b   # open writers A and B"
echo "  ollama pull qwen3-vl:8b         # small VLM judge"
echo "  nvidia-smi                      # during a call: the model must be on the GPU"
