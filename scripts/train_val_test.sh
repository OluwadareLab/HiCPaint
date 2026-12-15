#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="src/configs/config.yaml"
OUT_FOLDER_NAME=""
NGPUS="${NGPUS:-1}"
TEST_BATCH_SIZE=""
SKIP_TRAIN=0
SKIP_VAL=0
SKIP_TEST=0
PYTHON_BIN="${PYTHON_BIN:-}"

usage() {
  cat <<'EOF'
Usage: bash scripts/train_val_test.sh [options] [config.yaml]

Runs the full HiCPaint pipeline step by step using config.yaml:
  [1/3] Train        (runner.py)
  [2/3] Val          (scripts/select_best_val.py --promote on 100% val)
  [3/3] Test         (scripts/infer.py on full test split: DDIM-25 & 1-Step)

Options:
  --config PATH            Config YAML (default: src/configs/config.yaml)
  --out-folder-name NAME   Optional subfolder under dir.output
  --gpus N                 Number of GPUs for training (default: 1; >1 uses torchrun DDP)
  --test-batch-size N      Batch size for test inference (default: training.eval_batch_size)
  --skip-train             Skip step [1/3] Train
  --skip-val               Skip step [2/3] Val
  --skip-test              Skip step [3/3] Test
  --python PATH            Python interpreter with PyTorch installed
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --out-folder-name)
      OUT_FOLDER_NAME="$2"
      shift 2
      ;;
    --gpus)
      NGPUS="$2"
      shift 2
      ;;
    --test-batch-size)
      TEST_BATCH_SIZE="$2"
      shift 2
      ;;
    --skip-train)
      SKIP_TRAIN=1
      shift
      ;;
    --skip-val)
      SKIP_VAL=1
      shift
      ;;
    --skip-test)
      SKIP_TEST=1
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      CONFIG="$1"
      shift
      ;;
  esac
done

if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: Config file not found: $CONFIG" >&2
  exit 1
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "/home/hc0783@unt.ad.unt.edu/.conda/envs/hicpaint/bin/python" ]]; then
    PYTHON_BIN="/home/hc0783@unt.ad.unt.edu/.conda/envs/hicpaint/bin/python"
  elif command -v python >/dev/null 2>&1 && python -c "import torch" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "ERROR: Could not find a Python interpreter with PyTorch. Pass --python PATH." >&2
    exit 1
  fi
fi

TORCHRUN_BIN="$(dirname "$PYTHON_BIN")/torchrun"
if [[ "$NGPUS" -gt 1 && ! -x "$TORCHRUN_BIN" ]]; then
  echo "ERROR: --gpus $NGPUS requested, but torchrun not found at $TORCHRUN_BIN" >&2
  exit 1
fi

mapfile -t CFG_INFO < <("$PYTHON_BIN" - "$CONFIG" "$OUT_FOLDER_NAME" <<'PY'
import sys
from src.configs import load_config

cfg_path = sys.argv[1]
out_folder = sys.argv[2] or None
cfg = load_config(cfg_path, out_folder_name=out_folder)
print(cfg.dir.output)
print(cfg.file.model)
print(cfg.device)
print(cfg.training.eval_batch_size)
PY
)
OUTPUT_DIR="${CFG_INFO[0]}"
BEST_MODEL="${CFG_INFO[1]}"
CFG_DEVICE="${CFG_INFO[2]}"
EVAL_BATCH_SIZE="${CFG_INFO[3]}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-$EVAL_BATCH_SIZE}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="${OUTPUT_DIR}/train_val_test.log"
exec > >(tee -a "$LOG_FILE") 2>&1

COMMON_ARGS=(--config "$CONFIG")
if [[ -n "$OUT_FOLDER_NAME" ]]; then
  COMMON_ARGS+=(--out-folder-name "$OUT_FOLDER_NAME")
fi

CUDA_ARGS=()
if [[ "${CFG_DEVICE,,}" == cuda* ]]; then
  "$PYTHON_BIN" - "$CFG_DEVICE" <<'PY'
import sys, torch
dev = sys.argv[1]
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA requested in config, but torch.cuda.is_available() is False.")
torch.zeros(1, device=dev)
print(f"GPU ready      : {torch.cuda.get_device_name(torch.device(dev).index or 0)} ({dev})")
PY
  CUDA_ARGS=(--require-cuda)
fi

echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] HiCPaint Train -> Val -> Test"
echo "Config         : $CONFIG"
echo "Python         : $PYTHON_BIN"
echo "GPUs           : $NGPUS"
echo "Output dir     : $OUTPUT_DIR"
echo "Best model     : $BEST_MODEL"
echo "Test batch size: $TEST_BATCH_SIZE"
echo "Log file       : $LOG_FILE"
echo "============================================================"

# ------------------------------------------------------------
# Step 1: Train
# ------------------------------------------------------------
if [[ "$SKIP_TRAIN" -eq 0 ]]; then
  echo ""
  echo "[1/3] Training..."
  if [[ "$NGPUS" -gt 1 ]]; then
    "$TORCHRUN_BIN" --nproc_per_node="$NGPUS" runner.py "${COMMON_ARGS[@]}" --distributed
  else
    "$PYTHON_BIN" runner.py "${COMMON_ARGS[@]}"
  fi
else
  echo ""
  echo "[1/3] Skipping training (--skip-train)"
fi

# ------------------------------------------------------------
# Step 2: Validation (100% val checkpoint selection)
# ------------------------------------------------------------
if [[ "$SKIP_VAL" -eq 0 ]]; then
  echo ""
  echo "[2/3] Validating candidates on 100% val & promoting best_model.pt..."
  "$PYTHON_BIN" scripts/select_best_val.py \
    "${COMMON_ARGS[@]}" \
    "${CUDA_ARGS[@]}" \
    --promote
else
  echo ""
  echo "[2/3] Skipping validation (--skip-val)"
fi

if [[ "$SKIP_TEST" -eq 0 ]]; then
  if [[ ! -f "$BEST_MODEL" ]]; then
    echo "ERROR: Best checkpoint not found for testing: $BEST_MODEL" >&2
    exit 1
  fi

  # ----------------------------------------------------------
  # Step 3: Test (full test split: DDIM-25 & 1-Step)
  # ----------------------------------------------------------
  echo ""
  echo "[3/3] Testing $BEST_MODEL on full test split (DDIM-25)..."
  "$PYTHON_BIN" scripts/infer.py \
    "${COMMON_ARGS[@]}" \
    "${CUDA_ARGS[@]}" \
    --checkpoint "$BEST_MODEL" \
    --split test \
    --num-samples 0 \
    --batch-size "$TEST_BATCH_SIZE" \
    --sample-steps 25 \
    --output-dir "${OUTPUT_DIR}/inference_ddim25"

  echo ""
  echo "[3/3] Testing $BEST_MODEL on full test split (1-Step)..."
  "$PYTHON_BIN" scripts/infer.py \
    "${COMMON_ARGS[@]}" \
    "${CUDA_ARGS[@]}" \
    --checkpoint "$BEST_MODEL" \
    --split test \
    --num-samples 0 \
    --batch-size "$TEST_BATCH_SIZE" \
    --sample-steps 1 \
    --output-dir "${OUTPUT_DIR}/inference_1step"
else
  echo ""
  echo "[3/3] Skipping test (--skip-test)"
fi

echo ""
echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline Complete"
echo "============================================================"
if [[ -f "${OUTPUT_DIR}/val_pareto_ranking.csv" ]]; then
  echo "--- Validation Ranking (${OUTPUT_DIR}/val_pareto_ranking.csv) ---"
  cat "${OUTPUT_DIR}/val_pareto_ranking.csv"
  echo ""
fi
for name_dir in "DDIM-25|${OUTPUT_DIR}/inference_ddim25" "1-Step|${OUTPUT_DIR}/inference_1step"; do
  name="${name_dir%%|*}"
  dir="${name_dir#*|}"
  if [[ -f "${dir}/inference_metrics.csv" ]]; then
    echo "--- Test ${name} (${dir}/inference_metrics.csv) ---"
    cat "${dir}/inference_metrics.csv"
    echo ""
  fi
done
