#!/usr/bin/env bash
# Run server in the model environment, client/plan in the RoboCasa365 environment.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO_ROOT"
PORT=${PORT:-5678}
SEED=${SEED:-7}
N_EPISODES=${N_EPISODES:-50}
N_ENVS=${N_ENVS:-1}
N_ACT=${N_ACT:-}
PYTHON_BIN=${PYTHON_BIN:-python}
mode=${1:-}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  server)
    : "${CKPT:?Set CKPT to the exact trained checkpoint}"
    exec "$PYTHON_BIN" -m deployment.model_server.server_policy       --ckpt_path "$CKPT" --port "$PORT" --seed "$SEED" --use_bf16 "$@"
    ;;
  client|plan)
    opts=(--args.port "$PORT" --args.seed "$SEED"
          --args.n-episodes "$N_EPISODES" --args.n-envs "$N_ENVS"
          --args.output-dir "${OUTPUT_DIR:-results/robocasa365_target50}")
    [[ -z "$N_ACT" ]] || opts+=(--args.n-action-steps "$N_ACT")
    [[ -z "${CKPT:-}" ]] || opts+=(--args.pretrained-path "$CKPT")
    [[ -z "${ENV_NAME:-}" ]] || opts+=(--args.env-name "$ENV_NAME")
    [[ -z "${MAX_STEPS:-}" ]] || opts+=(--args.max-episode-steps "$MAX_STEPS")
    [[ "$mode" != plan ]] || opts+=(--args.plan-only)
    exec "$PYTHON_BIN" -m examples.simBenchmarks.Robocasa_365.eval_files.simulation_env "${opts[@]}" "$@"
    ;;
  *)
    echo "Usage: CKPT=/path/to/checkpoint bash $0 server"
    echo "       CKPT=/path/to/checkpoint OUTPUT_DIR=/new/results bash $0 client"
    echo "       OUTPUT_DIR=/plan bash $0 plan"
    echo "Default: target50, 50 episodes/task, official task horizons, execution length from checkpoint metadata (legacy 8, aligned 16)."
    echo "ENV_NAME selects one task; MAX_STEPS explicitly overrides the official horizon."
    exit 2
    ;;
esac
