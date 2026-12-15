#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="src/configs/config.yaml"
STOP_TRAIN=0
PEAK_ONLY=0
PEAK_MIN_STEP=50000
EVAL_BATCH_SIZE=256
INFER_BATCH_SIZE=128
SPARSE=true
MAX_ZERO_FRAC=""
ALLOW_CPU=0
NO_COMPILE=0
PYTHON_BIN="${PYTHON_BIN:-}"

usage() {
  cat <<'EOF'
Usage: bash scripts/select_and_eval.sh [options]

Stops/verifies training is inactive, quarantines any NaN/Inf checkpoints,
runs 100%-val checkpoint re-ranking (scripts/select_best_val.py), and then
evaluates the winning best_model.pt on the full test split (DDIM-25 + 1-Step).

Options:
  --config PATH            Config YAML (default: src/configs/config.yaml)
  --stop-train             Stop any active runner.py / src.train_lib process first
  --peak-only              Skip grid/pareto checkpoints below --peak-min-step
  --peak-min-step N        Minimum step when --peak-only is set (default: 50000)
  --eval-batch-size N      Batch size for select_best_val.py (default: 128)
  --infer-batch-size N     Batch size for infer.py (default: 128)
  --sparse [true|false]    Enable/disable sparsity filtering (default: true)
  --no-sparse              Disable sparsity filtering (keep all samples; zf=1.0)
  --max-zero-frac F        Max zero fraction when --sparse is true (default: 0.5)
  --allow-cpu              Allow CPU fallback if CUDA fails to initialize (slow)
  --no-compile             Disable torch.compile during selection and inference
  --python PATH            Python interpreter with torch installed
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --stop-train)
      STOP_TRAIN=1
      shift
      ;;
    --peak-only)
      PEAK_ONLY=1
      shift
      ;;
    --peak-min-step)
      PEAK_MIN_STEP="$2"
      shift 2
      ;;
    --eval-batch-size)
      EVAL_BATCH_SIZE="$2"
      shift 2
      ;;
    --infer-batch-size)
      INFER_BATCH_SIZE="$2"
      shift 2
      ;;
    --sparse)
      if [[ $# -ge 2 && "${2,,}" =~ ^(true|false|1|0)$ ]]; then
        case "${2,,}" in
          true|1) SPARSE=true ;;
          false|0) SPARSE=false ;;
        esac
        shift 2
      else
        SPARSE=true
        shift
      fi
      ;;
    --no-sparse)
      SPARSE=false
      shift
      ;;
    --max-zero-frac)
      MAX_ZERO_FRAC="$2"
      SPARSE=true
      shift 2
      ;;
    --allow-cpu)
      ALLOW_CPU=1
      shift
      ;;
    --no-compile)
      NO_COMPILE=1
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
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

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

if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: Config file not found: $CONFIG" >&2
  exit 1
fi

mapfile -t CFG_PATHS < <("$PYTHON_BIN" - "$CONFIG" <<'PY'
import sys
from src.configs import load_config

cfg = load_config(sys.argv[1])
print(cfg.dir.output)
print(cfg.dir.model_state)
print(cfg.file.model)
print(cfg.device)
PY
)
OUTPUT_DIR="${CFG_PATHS[0]}"
CKPT_DIR="${CFG_PATHS[1]}"
BEST_MODEL_PATH="${CFG_PATHS[2]}"
CFG_DEVICE="${CFG_PATHS[3]}"

mkdir -p "$OUTPUT_DIR"
RUN_LOG="${OUTPUT_DIR}/select_and_eval.log"
exec > >(tee -a "$RUN_LOG") 2>&1

if [[ "$SPARSE" == "true" ]]; then
  MAX_ZERO_FRAC="${MAX_ZERO_FRAC:-0.5}"
  SPARSE_ARGS=(--filter-sparse --max-zero-frac "$MAX_ZERO_FRAC")
else
  MAX_ZERO_FRAC="1.0"
  SPARSE_ARGS=(--no-filter-sparse)
fi

echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting post-training selection & evaluation"
echo "Config       : $CONFIG"
echo "Python       : $PYTHON_BIN"
echo "Output dir   : $OUTPUT_DIR"
echo "Checkpoints  : $CKPT_DIR"
echo "Sparse filter: $SPARSE (max_zero_frac=$MAX_ZERO_FRAC)"
echo "Log file     : $RUN_LOG"

DEVICE_ARGS=()
COMPILE_ARGS=()
if [[ "$NO_COMPILE" -eq 1 ]]; then
  COMPILE_ARGS=(--no-use-compile)
fi

if [[ "${CFG_DEVICE,,}" == cuda* ]]; then
  GPU_PROBE="$("$PYTHON_BIN" - "$CFG_DEVICE" 2>&1 <<'PY' || true
import sys, torch
dev = sys.argv[1]
try:
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False")
        sys.exit(1)
    torch.zeros(1, device=dev)
    idx = torch.device(dev).index or 0
    print(f"OK: {torch.cuda.get_device_name(idx)} ({dev})")
except Exception as exc:
    print(f"FAIL: {exc}")
    sys.exit(1)
PY
)"
  if [[ "$GPU_PROBE" == OK:* ]]; then
    echo "Accelerator  : ${GPU_PROBE#OK: }"
    DEVICE_ARGS=(--require-cuda)
  else
    echo "Accelerator  : CUDA init failed (${GPU_PROBE})" >&2
    if [[ "$ALLOW_CPU" -eq 1 ]]; then
      echo "WARNING: --allow-cpu specified; running on CPU (this will be very slow)." >&2
      DEVICE_ARGS=(--device cpu)
    else
      echo "ERROR: Refusing to silently fall back to CPU (which triggers pin_memory warning and ~1000x slowdown)." >&2
      echo "       Check GPU/driver status or host memory, or re-run with --allow-cpu if intentional." >&2
      exit 1
    fi
  fi
else
  echo "Accelerator  : $CFG_DEVICE"
fi
echo "============================================================"

# # 1. Check / stop active training jobs for this workspace so checkpoints aren't mutated mid-eval.
# TRAIN_PIDS="$(pgrep -f "python.*(runner\.py|src\.train_lib)" || true)"
# if [[ -n "$TRAIN_PIDS" ]]; then
#   if [[ "$STOP_TRAIN" -eq 1 ]]; then
#     echo "[1/5] Stopping active training PID(s): $TRAIN_PIDS"
#     # shellcheck disable=SC2086
#     kill -TERM $TRAIN_PIDS 2>/dev/null || true
#     for _ in $(seq 1 30); do
#       sleep 1
#       if ! pgrep -f "python.*(runner\.py|src\.train_lib)" >/dev/null 2>&1; then
#         break
#       fi
#     done
#     if pgrep -f "python.*(runner\.py|src\.train_lib)" >/dev/null 2>&1; then
#       echo "ERROR: Training process did not exit after 30s SIGTERM. Stop it manually and re-run." >&2
#       exit 1
#     fi
#     echo "      Training stopped cleanly."
#   else
#     echo "ERROR: Training appears to be running (PID(s): $TRAIN_PIDS)." >&2
#     echo "       Re-run with --stop-train (or stop training manually) first." >&2
#     exit 1
#   fi
# else
#   echo "[1/5] No active training process detected."
# fi

# # 2. Quarantine any NaN/Inf checkpoints so 100%-val eval never wastes time on poisoned weights.
# echo "[2/5] Scanning checkpoints for NaN/Inf weights..."
# "$PYTHON_BIN" - "$CKPT_DIR" <<'PY'
# import os
# import shutil
# import sys
# import torch

# ckpt_dir = sys.argv[1]
# quarantine_dir = os.path.join(ckpt_dir, "_nan_quarantine")
# targets = []
# for sub in ("pareto", "grid"):
#     d = os.path.join(ckpt_dir, sub)
#     if os.path.isdir(d):
#         for fn in sorted(os.listdir(d)):
#             if fn.endswith(".pt"):
#                 targets.append((sub, os.path.join(d, fn)))
# for fn in ("best_model.pt", "best_val_loss.pt"):
#     p = os.path.join(ckpt_dir, fn)
#     if os.path.isfile(p):
#         targets.append(("root", p))

# bad = 0
# for group, path in targets:
#     try:
#         payload = torch.load(path, map_location="cpu")
#     except Exception as exc:
#         print(f"      WARNING: unreadable checkpoint {path}: {exc}")
#         continue
#     state = (
#         payload.get("ema_model") or payload.get("model") or payload
#         if isinstance(payload, dict)
#         else payload
#     )
#     has_nonfinite = False
#     if isinstance(state, dict):
#         for v in state.values():
#             if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
#                 has_nonfinite = True
#                 break
#     if has_nonfinite:
#         bad += 1
#         dst_dir = os.path.join(quarantine_dir, group)
#         os.makedirs(dst_dir, exist_ok=True)
#         dst = os.path.join(dst_dir, os.path.basename(path))
#         shutil.move(path, dst)
#         print(f"      Quarantined NaN/Inf checkpoint -> {dst}")

# if bad == 0:
#     print("      All candidate checkpoints are finite.")
# PY

# # Optional: temporarily hide early checkpoints (< PEAK_MIN_STEP) if --peak-only was requested.
# SKIPPED_DIR="${CKPT_DIR}/_skipped_early"
# restore_early() {
#   if [[ -d "$SKIPPED_DIR" ]]; then
#     for sub in pareto grid; do
#       if [[ -d "${SKIPPED_DIR}/${sub}" ]]; then
#         mkdir -p "${CKPT_DIR}/${sub}"
#         find "${SKIPPED_DIR}/${sub}" -maxdepth 1 -name "*.pt" -exec mv -t "${CKPT_DIR}/${sub}" {} +
#       fi
#     done
#     rm -rf "$SKIPPED_DIR"
#   fi
# }
# trap restore_early EXIT

# if [[ "$PEAK_ONLY" -eq 1 ]]; then
#   echo "[2b/5] --peak-only enabled: hiding pareto/grid checkpoints with step < $PEAK_MIN_STEP..."
#   "$PYTHON_BIN" - "$CKPT_DIR" "$SKIPPED_DIR" "$PEAK_MIN_STEP" <<'PY'
# import os
# import re
# import shutil
# import sys

# ckpt_dir, skipped_dir, min_step = sys.argv[1], sys.argv[2], int(sys.argv[3])
# pat = re.compile(r"^(?:step|epoch)_(\d+)\.pt$")
# for sub in ("pareto", "grid"):
#     d = os.path.join(ckpt_dir, sub)
#     if not os.path.isdir(d):
#         continue
#     for fn in sorted(os.listdir(d)):
#         m = pat.match(fn)
#         if m and int(m.group(1)) < min_step:
#             dst_dir = os.path.join(skipped_dir, sub)
#             os.makedirs(dst_dir, exist_ok=True)
#             shutil.move(os.path.join(d, fn), os.path.join(dst_dir, fn))
#             print(f"      Temporarily skipped {sub}/{fn}")
# PY
# fi

# # 3. Run 100%-val checkpoint selection and promote the winner to best_model.pt.
# echo "[3/5] Running 100%-val selection (scripts/select_best_val.py)..."
# "$PYTHON_BIN" scripts/select_best_val.py \
#   --config "$CONFIG" \
#   --eval-batch-size "$EVAL_BATCH_SIZE" \
#   "${SPARSE_ARGS[@]}" \
#   "${DEVICE_ARGS[@]}" \
#   "${COMPILE_ARGS[@]}" \
#   --promote

# 4. Run full test-set evaluation using the promoted best_model.pt (DDIM-25 & 1-Step).
echo "[4/5] Running full test split evaluation (DDIM-25)..."
"$PYTHON_BIN" scripts/infer.py \
  --config "$CONFIG" \
  --checkpoint "$BEST_MODEL_PATH" \
  --split test \
  --num-samples 0 \
  --batch-size "$INFER_BATCH_SIZE" \
  --sample-steps 25 \
  "${SPARSE_ARGS[@]}" \
  "${DEVICE_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  --output-dir "${OUTPUT_DIR}/inference_ddim25"

echo "[5/5] Running full test split evaluation (1-Step)..."
"$PYTHON_BIN" scripts/infer.py \
  --config "$CONFIG" \
  --checkpoint "$BEST_MODEL_PATH" \
  --split test \
  --num-samples 0 \
  --batch-size "$INFER_BATCH_SIZE" \
  --sample-steps 1 \
  "${SPARSE_ARGS[@]}" \
  "${DEVICE_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  --output-dir "${OUTPUT_DIR}/inference_1step"

echo ""
echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE — Summary Results"
echo "============================================================"

if [[ -f "${OUTPUT_DIR}/val_pareto_ranking.csv" ]]; then
  echo "--- 100% Val Ranking (${OUTPUT_DIR}/val_pareto_ranking.csv) ---"
  cat "${OUTPUT_DIR}/val_pareto_ranking.csv"
  echo ""
fi

if [[ -f "${OUTPUT_DIR}/val_best_by_group.csv" ]]; then
  echo "--- 100% Val Winner By Group (${OUTPUT_DIR}/val_best_by_group.csv) ---"
  cat "${OUTPUT_DIR}/val_best_by_group.csv"
  echo ""
fi

for run_spec in \
  "DDIM-25|${OUTPUT_DIR}/inference_ddim25" \
  "1-Step|${OUTPUT_DIR}/inference_1step"; do
  name="${run_spec%%|*}"
  dir="${run_spec#*|}"
  for fname in inference_metrics.csv metrics.csv; do
    if [[ -f "${dir}/${fname}" ]]; then
      echo "--- Test Split ${name} (${dir}/${fname}) ---"
      cat "${dir}/${fname}"
      echo ""
      break
    fi
  done
done
