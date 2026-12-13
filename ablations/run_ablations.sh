#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-/home/hc0783@unt.ad.unt.edu/.conda/envs/hicpaint/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$(dirname "${PYTHON_BIN}")/torchrun}"
NGPUS="${NGPUS:-1}"
RUN_SELECT_VAL="${RUN_SELECT_VAL:-1}"

run_one() {
  local run_id="$1"
  local cfg="$2"
  echo "============================================================"
  echo "[ABLATION] Starting ${run_id} (${cfg})"
  echo "============================================================"
  if [[ "${NGPUS}" -gt 1 ]]; then
    "${TORCHRUN_BIN}" --nproc_per_node="${NGPUS}" runner.py --config "${cfg}" --distributed
  else
    "${PYTHON_BIN}" runner.py --config "${cfg}"
  fi
  if [[ "${RUN_SELECT_VAL}" == "1" ]]; then
    "${PYTHON_BIN}" scripts/select_best_val.py --config "${cfg}"
  fi
}

# --- 01_a00_reduced_base: Reduced 4/2 baseline anchor ---
run_01_a00_reduced_base() {
  run_one "01_a00_reduced_base" "ablations/configs/01_a00_reduced_base.yaml"
}

# --- 02_a01_no_ffc: Remove FFC residual blocks ---
run_02_a01_no_ffc() {
  run_one "02_a01_no_ffc" "ablations/configs/02_a01_no_ffc.yaml"
}

# --- 03_a02_no_lg: Remove LocalGlobalBlock stage ---
run_03_a02_no_lg() {
  run_one "03_a02_no_lg" "ablations/configs/03_a02_no_lg.yaml"
}

# --- 04_a03_no_structure: Remove structure stream ---
run_04_a03_no_structure() {
  run_one "04_a03_no_structure" "ablations/configs/04_a03_no_structure.yaml"
}

# --- 05_a04_ffc_no_fourier: Swap FourierUnit for 3x3 conv ---
run_05_a04_ffc_no_fourier() {
  run_one "05_a04_ffc_no_fourier" "ablations/configs/05_a04_ffc_no_fourier.yaml"
}

# --- 06_a05_depth_6_3: Mid-capacity DiT 6/3 ---
run_06_a05_depth_6_3() {
  run_one "06_a05_depth_6_3" "ablations/configs/06_a05_depth_6_3.yaml"
}

# --- 07_a06_depth_8_4: Full cwm5 8/4 capacity at 40k ---
run_07_a06_depth_8_4() {
  run_one "07_a06_depth_8_4" "ablations/configs/07_a06_depth_8_4.yaml"
}

# --- 08_a07_ffc_skip: Add FFC -> conv_head skip connection ---
run_08_a07_ffc_skip() {
  run_one "08_a07_ffc_skip" "ablations/configs/08_a07_ffc_skip.yaml"
}

# --- 09_a08_diag_dist: Append |r-c|/H diagonal-distance channel ---
run_09_a08_diag_dist() {
  run_one "09_a08_diag_dist" "ablations/configs/09_a08_diag_dist.yaml"
}

# --- 10_a09_patch8_lg4: 8x8 patch size with lg_window=4, lg_pool=4 ---
run_10_a09_patch8_lg4() {
  run_one "10_a09_patch8_lg4" "ablations/configs/10_a09_patch8_lg4.yaml"
}

# --- 11_b01_lr_6e5: Lower lr=6e-5 ---
run_11_b01_lr_6e5() {
  run_one "11_b01_lr_6e5" "ablations/configs/11_b01_lr_6e5.yaml"
}

# --- 12_b02_lr_2e4: Higher lr=2e-4 ---
run_12_b02_lr_2e4() {
  run_one "12_b02_lr_2e4" "ablations/configs/12_b02_lr_2e4.yaml"
}

# --- 13_b03_dropout_010: Higher dropout=0.10 ---
run_13_b03_dropout_010() {
  run_one "13_b03_dropout_010" "ablations/configs/13_b03_dropout_010.yaml"
}

# --- 14_b04_wd_005: Higher weight_decay=0.05 ---
run_14_b04_wd_005() {
  run_one "14_b04_wd_005" "ablations/configs/14_b04_wd_005.yaml"
}

# --- 15_b05_no_gan: Disable PatchGAN and feature matching ---
run_15_b05_no_gan() {
  run_one "15_b05_no_gan" "ablations/configs/15_b05_no_gan.yaml"
}

# --- 16_b06_no_struct_loss: Disable Hi-C structural loss terms ---
run_16_b06_no_struct_loss() {
  run_one "16_b06_no_struct_loss" "ablations/configs/16_b06_no_struct_loss.yaml"
}

# --- 17_b07_dist_spectral: Enable dist_weight=0.1 and spectral_weight=0.05 ---
run_17_b07_dist_spectral() {
  run_one "17_b07_dist_spectral" "ablations/configs/17_b07_dist_spectral.yaml"
}

# --- 18_b08_zero_hole_0: Disable t=T-1 zero-hole training bias ---
run_18_b08_zero_hole_0() {
  run_one "18_b08_zero_hole_0" "ablations/configs/18_b08_zero_hole_0.yaml"
}

# --- 19_c01_cwm5_seed123: Full 146k cwm5 confirmation seed=123 ---
run_19_c01_cwm5_seed123() {
  run_one "19_c01_cwm5_seed123" "ablations/configs/19_c01_cwm5_seed123.yaml"
}

# --- 20_c02_cwm5_seed777: Full 146k cwm5 confirmation seed=777 ---
run_20_c02_cwm5_seed777() {
  run_one "20_c02_cwm5_seed777" "ablations/configs/20_c02_cwm5_seed777.yaml"
}

# --- 21_c03_winner_seed123: Full 146k reduced/winner confirmation seed=123 ---
run_21_c03_winner_seed123() {
  run_one "21_c03_winner_seed123" "ablations/configs/21_c03_winner_seed123.yaml"
}

# --- 22_c04_winner_seed777: Full 146k reduced/winner confirmation seed=777 ---
run_22_c04_winner_seed777() {
  run_one "22_c04_winner_seed777" "ablations/configs/22_c04_winner_seed777.yaml"
}

run_phase_a() {
  run_01_a00_reduced_base
  run_02_a01_no_ffc
  run_03_a02_no_lg
  run_04_a03_no_structure
  run_05_a04_ffc_no_fourier
  run_06_a05_depth_6_3
  run_07_a06_depth_8_4
  run_08_a07_ffc_skip
  run_09_a08_diag_dist
  run_10_a09_patch8_lg4
}

run_phase_b() {
  run_11_b01_lr_6e5
  run_12_b02_lr_2e4
  run_13_b03_dropout_010
  run_14_b04_wd_005
  run_15_b05_no_gan
  run_16_b06_no_struct_loss
  run_17_b07_dist_spectral
  run_18_b08_zero_hole_0
}

run_phase_c() {
  run_19_c01_cwm5_seed123
  run_20_c02_cwm5_seed777
  run_21_c03_winner_seed123
  run_22_c04_winner_seed777
}

usage() {
  echo "Usage: $0 {all|phase_a|phase_b|phase_c|<run_id>}"
  echo "Available run IDs:"
  echo "  01_a00_reduced_base (phase_a): Reduced 4/2 baseline anchor"
  echo "  02_a01_no_ffc (phase_a): Remove FFC residual blocks"
  echo "  03_a02_no_lg (phase_a): Remove LocalGlobalBlock stage"
  echo "  04_a03_no_structure (phase_a): Remove structure stream"
  echo "  05_a04_ffc_no_fourier (phase_a): Swap FourierUnit for 3x3 conv"
  echo "  06_a05_depth_6_3 (phase_a): Mid-capacity DiT 6/3"
  echo "  07_a06_depth_8_4 (phase_a): Full cwm5 8/4 capacity at 40k"
  echo "  08_a07_ffc_skip (phase_a): Add FFC -> conv_head skip connection"
  echo "  09_a08_diag_dist (phase_a): Append |r-c|/H diagonal-distance channel"
  echo "  10_a09_patch8_lg4 (phase_a): 8x8 patch size with lg_window=4, lg_pool=4"
  echo "  11_b01_lr_6e5 (phase_b): Lower lr=6e-5"
  echo "  12_b02_lr_2e4 (phase_b): Higher lr=2e-4"
  echo "  13_b03_dropout_010 (phase_b): Higher dropout=0.10"
  echo "  14_b04_wd_005 (phase_b): Higher weight_decay=0.05"
  echo "  15_b05_no_gan (phase_b): Disable PatchGAN and feature matching"
  echo "  16_b06_no_struct_loss (phase_b): Disable Hi-C structural loss terms"
  echo "  17_b07_dist_spectral (phase_b): Enable dist_weight=0.1 and spectral_weight=0.05"
  echo "  18_b08_zero_hole_0 (phase_b): Disable t=T-1 zero-hole training bias"
  echo "  19_c01_cwm5_seed123 (phase_c): Full 146k cwm5 confirmation seed=123"
  echo "  20_c02_cwm5_seed777 (phase_c): Full 146k cwm5 confirmation seed=777"
  echo "  21_c03_winner_seed123 (phase_c): Full 146k reduced/winner confirmation seed=123"
  echo "  22_c04_winner_seed777 (phase_c): Full 146k reduced/winner confirmation seed=777"
}

TARGET="${1:-}"
case "${TARGET}" in
  all)
    run_phase_a
    run_phase_b
    run_phase_c
    ;;
  phase_a|phase_b|phase_c)
    "run_${TARGET}"
    ;;
  01_a00_reduced_base)
    run_01_a00_reduced_base
    ;;
  02_a01_no_ffc)
    run_02_a01_no_ffc
    ;;
  03_a02_no_lg)
    run_03_a02_no_lg
    ;;
  04_a03_no_structure)
    run_04_a03_no_structure
    ;;
  05_a04_ffc_no_fourier)
    run_05_a04_ffc_no_fourier
    ;;
  06_a05_depth_6_3)
    run_06_a05_depth_6_3
    ;;
  07_a06_depth_8_4)
    run_07_a06_depth_8_4
    ;;
  08_a07_ffc_skip)
    run_08_a07_ffc_skip
    ;;
  09_a08_diag_dist)
    run_09_a08_diag_dist
    ;;
  10_a09_patch8_lg4)
    run_10_a09_patch8_lg4
    ;;
  11_b01_lr_6e5)
    run_11_b01_lr_6e5
    ;;
  12_b02_lr_2e4)
    run_12_b02_lr_2e4
    ;;
  13_b03_dropout_010)
    run_13_b03_dropout_010
    ;;
  14_b04_wd_005)
    run_14_b04_wd_005
    ;;
  15_b05_no_gan)
    run_15_b05_no_gan
    ;;
  16_b06_no_struct_loss)
    run_16_b06_no_struct_loss
    ;;
  17_b07_dist_spectral)
    run_17_b07_dist_spectral
    ;;
  18_b08_zero_hole_0)
    run_18_b08_zero_hole_0
    ;;
  19_c01_cwm5_seed123)
    run_19_c01_cwm5_seed123
    ;;
  20_c02_cwm5_seed777)
    run_20_c02_cwm5_seed777
    ;;
  21_c03_winner_seed123)
    run_21_c03_winner_seed123
    ;;
  22_c04_winner_seed777)
    run_22_c04_winner_seed777
    ;;
  *)
    usage
    exit 1
    ;;
esac
