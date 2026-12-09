# Copy to envs/env.sh (git-ignored), edit, then: source envs/env.sh
export FERMATA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repository root
export CHECKPOINT_DIR="$FERMATA_ROOT/checkpoints"   # Qwen3-VL-4B-Instruct/, Qwen3-VL-OFT-*/, Qwen3-VL-PI-LIBERO-4in1/, sam3/sam3.pt, code_lora*/
export DATA_DIR="$FERMATA_ROOT/data"               # protocols/, datasets / rollouts
export FERMATA_VAULT_DIR="$DATA_DIR/vault"         # read-only multi-simulator trajectory vault
export RUN_DIR="$FERMATA_ROOT/runs"                # experiment outputs
export ROBOTWIN_ROOT="$FERMATA_ROOT/third_party/RoboTwin"
export STARVLA_ROOT="$FERMATA_ROOT/third_party/starVLA"
export VLA_EVAL_ROOT="$FERMATA_ROOT/third_party/vla-evaluation-harness/src"
export CAPTAIN_ROOT="$FERMATA_ROOT/third_party/CaPtain"        # only for the LIBERO-Plus reference stack
export LIBERO_PLUS_ROOT="$FERMATA_ROOT/third_party/LIBERO-plus"
export FERMATA_POLICY_PYTHON="$(command -v python)"            # interpreter of the policy env
export SAM3_CHECKPOINT="$CHECKPOINT_DIR/sam3/sam3.pt"      # open-vocabulary grounding
export PYTHONPATH="$STARVLA_ROOT:$VLA_EVAL_ROOT:${PYTHONPATH:-}"
export ROBODOJO_ROOT="$FERMATA_ROOT/third_party/RoboDojo"              # RoboDojo checkout (Dual ARX-X5 assets)
export DEPTH_ANYTHING_TRACED="$CHECKPOINT_DIR/depth_anything_v2_small/depth_anything_v2_small_traced.pt"
export FERMATA_SAM3_PYTHON="$(command -v python)"                     # interpreter of the SAM3 perception env
export WALLX_CHECKPOINT="$CHECKPOINT_DIR/robodojo/plan_b_wall_oss/checkpoint"
export WALLX_PROCESSOR="$CHECKPOINT_DIR/robodojo/plan_b_wall_oss/assets/processor"
# Legacy RUA_* variables (e.g. RUA_ROOT) are still honoured as fallbacks for every FERMATA_* variable.
