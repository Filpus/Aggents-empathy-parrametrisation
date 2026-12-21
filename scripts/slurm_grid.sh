#!/usr/bin/env bash
# Fallback for cards below 48 GB (default: scripts/slurm_grid_vllm.sh).
# Template of a SLURM job: own Ollama server on the GPU node + part of the public goods grid.
# Adjust the #SBATCH lines (partition, account, GPU type, time) to the cluster.
#
#   mkdir -p logs/slurm                                # once: SLURM opens --output before the script runs
#   sbatch scripts/slurm_grid.sh                       # whole grid of the default model
#   GAMES=1-16 VARIANTS=talk sbatch scripts/slurm_grid.sh
#
# Before the first job (on a login node with internet):
#   OLLAMA_MODELS=$OLLAMA_MODELS ollama pull "$OLLAMA_TAG"            # model weights
#   python -c "from huggingface_hub import snapshot_download as d; d('mixedbread-ai/mxbai-embed-large-v1')"
# Games already finished are skipped, so the same job can be submitted again after a timeout.
#
#SBATCH --job-name=pg-grid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"
mkdir -p logs/slurm

OLLAMA_TAG="${OLLAMA_TAG:-qwen3.5:27b}"
LABEL="${LABEL:-qwen27b}"
GAMES="${GAMES:-all}"
VARIANTS="${VARIANTS:-talk,nocom}"
CONCURRENT="${CONCURRENT:-1}"
NUM_CTX="${NUM_CTX:-32768}"
TIMEOUT="${TIMEOUT:-3600}"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/ollama_models}"
# own port per job, so two jobs on one node do not share a server
export OLLAMA_HOST="127.0.0.1:$((11434 + ${SLURM_JOB_ID:-0} % 1000))"
export OLLAMA_NUM_PARALLEL="$CONCURRENT"
export OLLAMA_CONTEXT_LENGTH="$NUM_CTX"
export HF_HUB_OFFLINE=1

ollama serve > "logs/slurm/ollama-${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true; wait "$OLLAMA_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -fs "http://$OLLAMA_HOST/api/version" > /dev/null; then break; fi
  sleep 2
done
curl -fs "http://$OLLAMA_HOST/api/version" > /dev/null || { echo "ollama serve did not start"; exit 1; }

"$PYTHON" scripts/run_grid.py \
  --model "ollama-$OLLAMA_TAG=$LABEL" \
  --games "$GAMES" \
  --variants "$VARIANTS" \
  --concurrent "$CONCURRENT" \
  --num-ctx "$NUM_CTX" \
  --timeout "$TIMEOUT" \
  --offline \
  --log-dir "logs/grid/${SLURM_JOB_ID:-local}"
