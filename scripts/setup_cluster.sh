#!/usr/bin/env bash
# One-time setup for scripts/slurm_grid_vllm.sh. Run from the repository root on a node WITH internet:
#   bash scripts/setup_cluster.sh
# Creates .venv (the game), .venv-vllm (the model server) and downloads the models to hf_models/.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-Qwen/Qwen3.6-27B-FP8}"
export HF_HOME="${HF_HOME:-$PWD/hf_models}"

command -v uv > /dev/null || { echo "uv is missing: pip install --user uv"; exit 1; }
git submodule update --init pathfinder

# the game: CPU only
[ -d .venv ] || uv venv .venv --python 3.11
uv pip install --python .venv --torch-backend cpu \
  -r requirements-test.txt --override requirements-test-overrides.txt

# the model server: separate, because it needs other versions of the same packages
[ -d .venv-vllm ] || uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm --torch-backend "${TORCH_BACKEND:-auto}" "vllm>=0.19.0"

# Qwen and the small embedding model used for the farmers' memory
.venv-vllm/bin/python - "$MODEL" << 'EOF'
import sys
from huggingface_hub import snapshot_download

for name in (sys.argv[1], "mixedbread-ai/mxbai-embed-large-v1"):
    path = snapshot_download(name, ignore_patterns=["*.gguf", "gguf/*", "onnx/*", "openvino/*"])
    print("downloaded", name, "->", path)
EOF
echo "SETUP FINISHED"
