# Copy to envs/env.sh (git-ignored), edit, then: source envs/env.sh
export RUA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repository root
export CHECKPOINT_DIR="$RUA_ROOT/checkpoints"   # Qwen3-VL-4B-Instruct/, Qwen3-VL-OFT-*/, Qwen3-VL-PI-LIBERO-4in1/, sam3/sam3.pt, code_lora*/
export DATA_DIR="$RUA_ROOT/data"               # protocols/, datasets / rollouts
export RUA_VAULT_DIR="$DATA_DIR/vault"         # read-only multi-simulator trajectory vault
export RUN_DIR="$RUA_ROOT/runs"                # experiment outputs
export ROBOTWIN_ROOT="$RUA_ROOT/third_party/RoboTwin"
export STARVLA_ROOT="$RUA_ROOT/third_party/starVLA"
export VLA_EVAL_ROOT="$RUA_ROOT/third_party/vla-evaluation-harness/src"
export CAPTAIN_ROOT="$RUA_ROOT/third_party/CaPtain"        # only for the LIBERO-Plus reference stack
export LIBERO_PLUS_ROOT="$RUA_ROOT/third_party/LIBERO-plus"
export RUA_POLICY_PYTHON="$(command -v python)"            # interpreter of the policy env
export SAM3_CHECKPOINT="$CHECKPOINT_DIR/sam3/sam3.pt"      # open-vocabulary grounding
export PYTHONPATH="$STARVLA_ROOT:$VLA_EVAL_ROOT:${PYTHONPATH:-}"
