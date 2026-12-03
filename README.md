# RUA-DualMode & RUA-Unified

**One Codebase, Multi-Benchmark, Zero Per-Benchmark Tuning.**

RUA turns a released Vision-Language-Action backbone (`StarVLA-QwenOFT`, `StarVLA-QwenPI`, or
`Wall-OSS-Qwen3.5-MoT`) into a single dual-mode policy that seamlessly switches between:

* **System 1 (`ACT` mode)** — emits native continuous action chunks with surgical VLM-only LoRA
  adapters *disabled* (`disable_adapter()`, proven bit-identical `0.0` drift by **Gate 0**), and
* **System 2 (`AGENT` mode)** — with the *same* backbone and `code_lora` (plus optional
  proprioceptive `contact_lora`) *enabled*, executes a universal **8-tool LiteHarness** under
  deterministic hierarchical memory $h_t = [S_t; F_t; R_t]$ ($K=3$),

governed by an embodiment-normalized public kinematic monitor and a calibrated, **provably
monotone** Endogenous **State Forking Router**.

```mermaid
flowchart LR
    O["Public RGB + Language + Proprioception"] --> A["System 1 ACT Mode<br/>(disable_adapter: 0.0 drift)"]
    A -->|action chunk| S["Simulator / Robot<br/>(EmbodimentConfig YAML)"]
    S --> M["Universal 19D Monitor<br/>(public qpos / EE only)"]
    M -->|endogenous h_q + kinematics| R{"Monotone State Forking Router<br/>(Platt+Isotonic + 2D-DP Envelope)"}
    R -->|continue| A
    R -->|switch| G["System 2 AGENT Mode<br/>(Same Backbone + Code LoRA)"]
    G -->|8 canonical tools + K=3 memory| H["Universal LiteHarness Executor<br/>(Occupied-Arm & Idle-Gripper Guards)"]
    H -->|handoff| A
```

---

## Unified Architecture (`rua_unified`)

Cross-benchmark differences across **RoboTwin 2.0**, **RoboDojo Plan A/B**, **LIBERO-Pro**, and
**LIBERO-Plus** are isolated strictly to objective hardware & sensor I/O YAML files under
`configs/embodiments/`. Every benchmark shares the **exact same** core engine and single locked
hyperparameter file (`configs/default_hyperparams.yaml`):

| Layer | Location | Responsibility |
| :--- | :--- | :--- |
| **Locked Shared Hyperparameters** | `configs/default_hyperparams.yaml` | Single global hyperparameters shared identically across all 4 benchmarks (`K=3`, `zoom=1.8x`, `rank=32/alpha=64`, `beta_kl=0.02`, `turn_balance_norm=true`, `aperture_deriv_threshold=0.035`, `monotone_envelope=true`) |
| **Hardware-Only Embodiments** | `configs/embodiments/{aloha_robotwin,arx_robodojo,franka_libero}.yaml` | Objective robot DoFs, joint names, public cameras, workspace envelope, gripper normalization, canonical `home_qpos`, and `${CHECKPOINT_DIR}` backbone bindings (rejects any tuning or per-task keys at load time) |
| **Backbone Adapters (0.0 Drift)** | `rua_unified/backbones/` | `StarVLAQwenOFTAdapter`, `StarVLAQwenPIAdapter`, `WallOSSQwen35MoTAdapter` with surgical VLM-only `code_lora` + optional `contact_lora` |
| **8 Canonical Tools & LiteHarness** | `rua_unified/core/{tools,memory,executor,compute_sandbox}.py` | `ground`, `inspect_wrist`, `compute` (AST-whitelisted sandbox), `move_pose` (`free`\|`contact`), `grasp_3d`, `place_3d`, `set_gripper`, `handoff` (`in_place_burst`\|`canonical_home`\|`direct_keep`) + Occupied-Arm Guard + Short-Budget Skip-Home Guard + Universal Idle Gripper Auto-Open Guard |
| **Monitor & Monotone Router** | `rua_unified/core/{monitor,router}.py` | 19D embodiment-normalized kinematic monitor + 8D chunk kinematics; 5-fold Platt+Isotonic router with 2D-DP monotone threshold envelope guaranteeing $\tau_0(\lambda_1) \le \tau_0(\lambda_2)$ and $\eta(\lambda_1) \ge \eta(\lambda_2)$ |
| **Unified Trainers & Vault Ingestor** | `rua_unified/core/{data_renderer,trainer_code_lora,trainer_contact_lora}.py` | Read-only trajectory renderer with zero-leakage blacklist, counterfactual-filtered SFT, zero `task_name` adaptive cutpoint GRPO ($\beta_{\mathrm{KL}}=0.02$, $\bar{M}/M_i$), and proprioceptive $|\Delta g_t| \ge 0.035$ contact-segment slicer |
| **Unified Runtime Entry Points** | `rua_unified/runtime.py` | `libero_unified_policy`, `robotwin_unified_policy`, `robodojo_unified_policy` consumed directly by `benchmarks/libero_pro`, `benchmarks/libero_plus`, and `benchmarks/robotwin` |
| **Static Compliance Auditor** | `rua_unified/audit/static_compliance.py` | Pure-CPU AST scanner verifying `0` privileged simulator ground-truth accesses and `0` per-task / per-benchmark hacks |

---

## Repository Layout

```text
rua_unified/             Primary cross-benchmark unified package (zero per-benchmark tuning)
  backbones/             StarVLA-QwenOFT, StarVLA-QwenPI, Wall-OSS-Qwen3.5-MoT zero-drift adapters
  core/                  8 canonical tools, LiteHarness h_t=[S_t;F_t;R_t], monitor, monotone router, trainers
  adapters/              Thin public-API bridges (RoboTwin, RoboDojo, LIBERO)
  audit/                 Static AST zero-GT & zero-hack compliance auditor
  scheduler/             GPU zero-conflict guard & read-only vault standby watcher
  runtime.py             Unified dual-mode policy factories (default for LIBERO-Pro & LIBERO-Plus)
  paths.py               Env-var path resolver (RUA_ROOT, CHECKPOINT_DIR, DATA_DIR, RUN_DIR, RUA_VAULT_DIR)
configs/
  default_hyperparams.yaml          Single locked global hyperparameters
  embodiments/                      aloha_robotwin.yaml, arx_robodojo.yaml, franka_libero.yaml
benchmarks/
  common/                SimEnvAdapter, unified 8-tool LiberoMujocoAdapter, counterfactual & closed-loop drivers
  libero_pro/            LIBERO-Pro launch scripts (wired to rua_unified.runtime:libero_unified_policy)
  libero_plus/           LIBERO-Plus launch scripts (wired to rua_unified.runtime:libero_unified_policy)
  robotwin/              RoboTwin 2.0 adapter + run_counterfactual.py / run_closed_loop.py
rua_dualmode/            Legacy / reference dual-mode stack and LIBERO-Plus contracts
envs/                    Conda / pip environment specs and env.example.sh
tests/                   Pure-CPU Gate 0 zero-drift, static AST compliance, monotone router, and engine tests
```

---

## Installation & Quickstart

```bash
git clone https://github.com/SanMumumu/RUA-DualMode.git && cd RUA-DualMode
cp envs/env.example.sh envs/env.sh && $EDITOR envs/env.sh && source envs/env.sh

# Policy / training environment
conda env create -f envs/policy.yml && conda activate rua-policy
git clone https://github.com/starVLA/starVLA "$STARVLA_ROOT" && pip install -e "$STARVLA_ROOT"
pip install -e ".[policy,dev]"
```

Simulators install into their own environments (see [`envs/README.md`](envs/README.md)):
RoboTwin 2.0 at `$ROBOTWIN_ROOT`; LIBERO-Pro / LIBERO-Plus via `envs/libero-requirements.txt` plus
the corresponding `libero` fork.

### Checkpoints Layout (`$CHECKPOINT_DIR`)

All checkpoint paths in `configs/embodiments/*.yaml` expand dynamically from `$CHECKPOINT_DIR`:

```text
$CHECKPOINT_DIR/
  Qwen3-VL-4B-Instruct/                     base VLM
  Qwen3-VL-OFT-RoboTwin2-All/               checkpoints/steps_140000_pytorch_model.pt
  Qwen3-VL-PI-LIBERO-4in1/                  checkpoints/steps_100000_pytorch_model.pt
  robodojo/plan_a_vlact_oft/                checkpoints/steps_100000_pytorch_model.pt
  robodojo/plan_b_wall_oss/                 checkpoint/
  sam3/sam3.pt                              open-vocabulary segmentation for `ground` (optional)
  code_lora_<suite>/adapter/                trained Code-LoRA adapter
```

---

## Gate 0 & Static AST Compliance Self-Checks (Pure CPU)

Run before every experiment (uses `0 MiB` GPU memory):

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
pytest tests -v
python -m rua_unified.audit.static_compliance --no-write
```

* `tests/test_embodiments_and_backbones.py` & `tests/test_gate0_zero_drift.py`: proves exact `0.0`
  drift under `disable_adapter()` across `StarVLA-QwenOFT`, `StarVLA-QwenPI`, and
  `Wall-OSS-Qwen3.5-MoT` (with both `code_lora` and `contact_lora` perturbed).
* `tests/test_zero_hack_and_gt_audit.py` & `tests/test_zero_privilege_ast.py`: verifies `0`
  privileged simulator ground-truth calls and `0` per-task / per-benchmark hacks.
* `tests/test_monotone_router_and_guard.py`: verifies nested monotone intervention sets across
  dense $\lambda \in [0, 0.005]$ and cluster GPU zero-conflict isolation.

---

## Running Benchmarks via `rua_unified`

### LIBERO-Pro & LIBERO-Plus (Single-Arm Franka, `configs/embodiments/franka_libero.yaml`)

Both `LIBERO-Pro` and `LIBERO-Plus` launch scripts automatically route through
`rua_unified.runtime:libero_unified_policy` and the unified 8-tool `LiberoMujocoAdapter` with zero
per-benchmark tuning:

```bash
# LIBERO-Pro: five-branch same-state counterfactual evaluation
python -m benchmarks.libero_pro.run_counterfactual --num-gpus 4 \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
  --router configs/router_head.example.json \
  --suites libero_spatial libero_goal --init-states 0:50 --output "$RUN_DIR/libero_pro_cf"

# LIBERO-Pro: end-to-end closed loop (--mode dual vs --mode act_only)
python -m benchmarks.libero_pro.run_closed_loop --num-gpus 8 --mode dual \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --init-states 0:50 --output "$RUN_DIR/libero_pro_cl"

# LIBERO-Plus: end-to-end closed loop (identical zero-tuning command)
python -m benchmarks.libero_plus.run_closed_loop --num-gpus 8 --mode dual \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --init-states 0:50 --output "$RUN_DIR/libero_plus_cl"
```

Set `RUA_LIBERO_MODULE` if your installed fork registers a different Python package name; pass
`--policy rua_dualmode.server.policies:libero_dual_policy` only if you explicitly want the legacy
policy factory.

### RoboTwin 2.0 (Bimanual ALOHA, `configs/embodiments/aloha_robotwin.yaml`)

```bash
python -m benchmarks.robotwin.run_counterfactual --num-gpus 4 \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_robotwin/adapter" \
  --router configs/router_head.example.json \
  --init-states 0:100 --output "$RUN_DIR/robotwin_cf"

python -m benchmarks.robotwin.run_closed_loop --num-gpus 4 --mode dual \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_robotwin/adapter" \
  --init-states 0:100 --output "$RUN_DIR/robotwin_cl"
```

---

## Notes & Data Hygiene

* All paths are resolved exclusively from environment variables (`RUA_ROOT`, `CHECKPOINT_DIR`,
  `DATA_DIR`, `RUN_DIR`, `RUA_VAULT_DIR`). Missing local weights or frozen protocol manifests cause
  the corresponding host-dependent tests to `pytest.skip` cleanly.
* No weights, datasets, rollouts, logs, or binary artifacts are tracked in this repository.

## License

[MIT](LICENSE)
