#!/usr/bin/env bash
# Isolated LIBERO-PLUS launcher: its own checkout on PYTHONPATH, its own LIBERO_CONFIG_PATH, its own GPUs,
# ports and shared-memory directory, so LIBERO-PRO and LIBERO-plus can share one machine without the two
# top-level `libero` packages shadowing each other (no `pip install -e` of the fork required).
#
# Usage: scripts/run_libero_plus.sh <closed_loop|counterfactual|check> [benchmark args...]
#   e.g. scripts/run_libero_plus.sh closed_loop --num-gpus 4 --mode dual --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
#        --init-states 0:10 --output "$RUN_DIR/libero_plus_cl"
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${FERMATA_ROOT:=$REPO}"
: "${FERMATA_WORK_DIR:=$FERMATA_ROOT}"
: "${LIBERO_PLUS_ROOT:?set LIBERO_PLUS_ROOT to your LIBERO-PLUS checkout (directory containing libero/libero)}"
: "${LIBERO_CONFIG_PATH:=$FERMATA_WORK_DIR/configs/libero_plus}"
: "${CUDA_VISIBLE_DEVICES=4,5,6,7}"
: "${FERMATA_PORT_BASE:=22100}"
: "${FERMATA_SHM_DIR:=/dev/shm/fermata_plus}"
: "${MUJOCO_GL:=egl}"
export FERMATA_ROOT FERMATA_WORK_DIR LIBERO_PLUS_ROOT LIBERO_CONFIG_PATH CUDA_VISIBLE_DEVICES FERMATA_PORT_BASE FERMATA_SHM_DIR MUJOCO_GL
export PYTHONPATH="$LIBERO_PLUS_ROOT:$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$LIBERO_CONFIG_PATH" "$FERMATA_SHM_DIR"
EXP="${1:?closed_loop, counterfactual or check}"; shift
if [ "$EXP" = "check" ]; then
  # Isolation check: libero must resolve inside $LIBERO_PLUS_ROOT and use the private config dir.
  exec python - <<'PY'
import os
from benchmarks.common.libero_mujoco import resolve_libero_module
from benchmarks.common.libero_protocol import assert_module_from_checkout, isolate_libero_checkout
mod = resolve_libero_module()
info = isolate_libero_checkout("libero_plus", libero_root=os.environ["LIBERO_PLUS_ROOT"],
                               config_path=os.environ["LIBERO_CONFIG_PATH"], module=mod)
print("libero module :", mod, "->", assert_module_from_checkout(mod, info["libero_root"]))
print("config        :", os.path.join(info["libero_config_path"], "config.yaml"))
print("GPUs / ports  :", os.environ["CUDA_VISIBLE_DEVICES"], os.environ["FERMATA_PORT_BASE"], os.environ["FERMATA_SHM_DIR"])
PY
fi
NGPU=$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
exec python -m "benchmarks.libero_plus.run_$EXP" --gpu-ids "$CUDA_VISIBLE_DEVICES" --num-gpus "$NGPU" \
  --libero-root "$LIBERO_PLUS_ROOT" --libero-config-path "$LIBERO_CONFIG_PATH" "$@"
