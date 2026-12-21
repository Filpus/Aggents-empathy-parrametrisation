#!/usr/bin/env bash
# SLURM job: own vLLM server on the GPU node + the public goods grid, several games at a time.
# Adjust the #SBATCH lines (partition, account, GPU type, time) to the cluster.
# Guide: docs/README_klaster_qwen27b.md. For cards below 48 GB: scripts/slurm_grid.sh (Ollama).
#
#   PILOT=1 sbatch scripts/slurm_grid_vllm.sh     # two games of 2 months
#   sbatch scripts/slurm_grid_vllm.sh             # whole grid; submit again to continue
#
#SBATCH --job-name=pg-qwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=pg-qwen-%j.out

set -uo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO" || exit 1
[ -f scripts/run_grid.py ] || { echo "submit the job from the repository root"; exit 1; }

MODEL="${MODEL:-Qwen/Qwen3.6-27B-FP8}"
LABEL="${LABEL:-qwen27b}"
GAMES="${GAMES:-all}"
VARIANTS="${VARIANTS:-nocom,talk}"
CONCURRENT="${CONCURRENT:-10}"
GPUS="${GPUS:-1}"
JOB="${SLURM_JOB_ID:-local}"
export HF_HOME="${HF_HOME:-$REPO/hf_models}" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

EXTRA=()
if [ "${PILOT:-0}" = 1 ]; then
  GAMES=31
  EXTRA=(--months 2 --code-version v9.0_pilot)
fi

mkdir -p logs/slurm
# a free port, so two jobs on one node do not share a server
PORT=$(.venv/bin/python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
export VLLM_BASE_URL="http://127.0.0.1:$PORT/v1"
SERVER_LOG="logs/slurm/vllm-$JOB.log"

# No sampling options here or in the games: vLLM then uses the producer's generation_config.json.
PATH="$REPO/.venv-vllm/bin:$PATH" vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$GPUS" \
  --max-model-len 65536 --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --language-model-only > "$SERVER_LOG" 2>&1 &
SERVER=$!
GRID=""
trap '[ -n "$GRID" ] && kill -TERM "$GRID" 2>/dev/null' TERM INT
trap 'kill "$SERVER" 2>/dev/null' EXIT

echo "waiting for the model server, log: $SERVER_LOG"
for _ in $(seq 1 360); do
  curl -fs "$VLLM_BASE_URL/models" > /dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "THE MODEL SERVER STOPPED:"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 10
done
curl -fs "$VLLM_BASE_URL/models" > /dev/null || { echo "THE MODEL SERVER DID NOT START WITHIN AN HOUR"; exit 1; }

# -u: progress lines appear in the job output at once
.venv/bin/python -u scripts/run_grid.py \
  --model "vllm-$MODEL=$LABEL" --games "$GAMES" --variants "$VARIANTS" \
  --concurrent "$CONCURRENT" --offline --log-dir "logs/grid/$JOB" ${EXTRA[@]+"${EXTRA[@]}"} &
GRID=$!
wait "$GRID"; CODE=$?
# a signal ends the first wait early: let the runner stop its games
if kill -0 "$GRID" 2>/dev/null; then wait "$GRID"; CODE=$?; fi
exit "$CODE"
