# Fermata: One-Model Dual-Mode Visuomotor Control and Agentic Recovery

**English** | [简体中文](README_zh.md)

**One backbone. Two modes. Zero per-benchmark tuning.**

Fermata turns a released Vision-Language-Action backbone (`StarVLA-QwenOFT`, `StarVLA-QwenPI`, or
`Wall-OSS-Qwen3.5-MoT`) into a single dual-mode policy that switches between:

* **System 1 (`ACT` mode)**: the backbone's native continuous action chunks, with the surgical
  VLM-only LoRA adapters *disabled* (`disable_adapter()`). **Gate 0** checks that the output drifts
  from the released checkpoint by exactly `0.0`.
* **System 2 (`AGENT` mode)**: the *same* backbone with `code_lora` (and an optional proprioceptive
  `contact_lora`) *enabled*. In this mode it drives a zero-privilege, RGB-only 3D tool harness with
  deterministic hierarchical memory $h_t = [S_t; F_t; R_t]$ ($K=3$).

An embodiment-normalized public kinematic monitor decides when to switch, together with a calibrated,
**provably monotone** endogenous router. Like the musical fermata, the policy *holds*: it pauses
native control, reasons and recovers, then resumes exactly where it stopped.

```mermaid
flowchart LR
    O["Public RGB + Language + Proprioception"] --> A["System 1 ACT Mode (disable_adapter: 0.0 drift)"]
    A -->|action chunk| S["Simulator / Robot (EmbodimentConfig YAML)"]
    S --> M["Universal 19D Monitor (public qpos / EE only)"]
    M -->|endogenous h_q + kinematics| R{"Monotone Endogenous Router (Platt+Isotonic + 2D-DP Envelope)"}
    R -->|continue| A
    R -->|switch| G["System 2 AGENT Mode (Same Backbone + Code LoRA)"]
    G -->|tool calls + K=3 memory| H["RGB-only 3D Tool Harness (metric depth, 3D scene table, 4-hook guards)"]
    H -->|home / direct_keep hand-off| A
```

---

## Highlights

| Mechanism | Where | What it does |
| :--- | :--- | :--- |
| **RGB-only geometrically calibrated metric depth** | `fermata/harness/{robotwin,robodojo}/metric_depth.py` | Converts Depth-Anything-V2 relative inverse depth into metric depth. The scale and shift come from public FK anchors, head-wrist stereo matched along epipolar rays, and dynamic tabletop RANSAC / plane sweep. The simulator's depth buffer is never read. |
| **First-round pre-grounded 3D scene table** | `fermata/harness/{robotwin,robodojo}/preground_scene.py` | Before the first agent decision (Turn-0), extracts noun phrases from the instruction, grounds them with SAM3, and lifts them to 3D. The resulting `[PRE-GROUNDED 3D SCENE]` table is injected into the prompt. |
| **4-hook closed-loop guards + home hand-off** | `fermata/harness/robotwin/{tool_bank,executor,handoff}.py`, `fermata/harness/robodojo/{primitives,handoff}.py` | Four hooks: a grasp-aperture self-check with retry, a batched IK neighborhood search, an occupied-arm guard with idle-gripper hygiene, and a zero-perturbation `direct_keep`. After recovery the policy hands control back to System 1 through a canonical home pose or `direct_keep`. |
| **2D-DP monotone endogenous router** | `fermata/harness/robotwin/router.py`, `fermata/harness/robodojo/router.py`, `fermata/core/router.py` | Uses 5-fold Platt + isotonic calibrated heads. An exact 2D dynamic program over $(\tau, \eta)$ guarantees $\tau(\lambda_a) \le \tau(\lambda_b)$ and $\eta(\lambda_a) \ge \eta(\lambda_b)$ for all $\lambda_a < \lambda_b$, under out-of-fold harm and intervention budgets. |
| **ARX-X5 dual-entry routing** | `fermata/harness/robodojo/{router,dual_server}.py` | **Entry 1 (Turn-0 gate):** reads frozen `h_0`, multi-sample flow dispersion, and the initial chunk kinematics. **Entry 2 (mid-episode stall gate):** reads 19D kinematics, the trigger reason, and URDFSphereFK-masked external scene motion. |
| **blake2b rolling flow noise** | `fermata/harness/robodojo/rolling_noise.py` | Deterministic per-step 63-bit seeds `blake2b(task, episode_seed, replan_idx)`, drawn from an isolated `torch.Generator`. Global RNG state is never touched, so concurrent serving stays bit-exact. |

---

## Unified Architecture

Cross-benchmark differences across **RoboTwin 2.0**, **RoboDojo**, **LIBERO**, **LIBERO-Pro**, and
**LIBERO-Plus** live only in hardware and sensor I/O YAML files under `configs/embodiments/`. Every
benchmark shares the same core engine and one locked hyperparameter file
(`configs/default_hyperparams.yaml`).

| Layer | Location | Responsibility |
| :--- | :--- | :--- |
| **Locked shared hyperparameters** | `configs/default_hyperparams.yaml` | One set of global hyperparameters shared by every benchmark (`K=3`, `zoom=1.8x`, `rank=32/alpha=64`, `beta_kl=0.02`, `turn_balance_norm=true`, `aperture_deriv_threshold=0.035`, `monotone_envelope=true`) |
| **Hardware-only embodiments** | `configs/embodiments/{aloha_robotwin,arx_robodojo,franka_libero}.yaml` | Robot DoFs, joint names, public cameras, workspace envelope, gripper normalization, canonical `home_qpos`, and `${CHECKPOINT_DIR}` backbone bindings. Tuning or per-task keys are rejected at load time. |
| **Backbone adapters (0.0 drift)** | `fermata/backbones/` | `StarVLAQwenOFTAdapter`, `StarVLAQwenPIAdapter`, `WallOSSQwen35MoTAdapter` with surgical VLM-only `code_lora` + optional `contact_lora` |
| **Canonical tools & LiteHarness** | `fermata/core/{tools,memory,executor,compute_sandbox}.py` | `ground`, `inspect_wrist`, `compute` (AST-whitelisted sandbox), `move_pose`, `grasp_3d`, `place_3d`, `set_gripper`, `handoff`, plus occupied-arm, short-budget skip-home, and idle-gripper guards |
| **3D tool harness** | `fermata/harness/` | Base harness (`ground` / `grasp_3d` / `nudge_3d`, IK fallback, loop guards), `ext` (`place_3d` + grammar-constrained decoding), `lite` (LiteHarness prompt, zoom crops, `press_3d`), `robotwin` (full RGB-only harness for Aloha-AgileX), and `robodojo` (Dual ARX-X5 + Wall-OSS dual-mode server) |
| **Monitor & monotone router** | `fermata/core/{monitor,router}.py`, `fermata/monitor/` | 19D embodiment-normalized kinematic monitor + 8D chunk kinematics; calibrated router with a 2D-DP monotone threshold envelope |
| **Unified trainers & vault ingestor** | `fermata/core/{data_renderer,trainer_code_lora,trainer_contact_lora}.py` | Read-only trajectory renderer with a zero-leakage blacklist, counterfactual-filtered SFT, adaptive-cutpoint GRPO with no `task_name` input, and a proprioceptive contact-segment slicer |
| **Unified runtime entry points** | `fermata/runtime.py` | `libero_unified_policy`, `robotwin_unified_policy`, `robodojo_unified_policy` |
| **Static compliance auditor** | `fermata/audit/static_compliance.py` | Pure-CPU AST scanner for privileged simulator ground-truth reads and per-task / per-benchmark hacks |

---

## Repository Layout

```text
fermata/                 The unified package
  core/                  Benchmark-agnostic tools, LiteHarness h_t=[S_t;F_t;R_t], monitor, monotone router, trainers
  backbones/             StarVLA-QwenOFT, StarVLA-QwenPI, Wall-OSS-Qwen3.5-MoT zero-drift adapters
  adapters/              Thin public-API bridges (RoboTwin, RoboDojo, LIBERO)
  harness/               Zero-privilege 3D tool harness
    ext/                 place_3d + grammar-constrained decoding
    lite/                LiteHarness prompt, zoom crops, press_3d, idle-arm guard
    robotwin/            Full RGB-only harness: metric depth, 3D scene table, 4-hook tool bank, step_vla, router
    robodojo/            Dual ARX-X5 harness, Wall-OSS dual-mode server, rolling noise, dual-entry router
  monitor/  router/      Proprioception-only monitors; State Forking Router & RL trigger training
  server/   training/    Single-backbone dual-mode policy server; Code-LoRA SFT / RFT trainers
  sim/      libero/      Simulator runtime glue (RoboTwin 2.0); LIBERO-Plus reference stack
  audit/    scheduler/   Static AST compliance auditor; GPU isolation guard & read-only vault watcher
  runtime.py  paths.py   Unified policy factories; env-var path resolver (FERMATA_ROOT, CHECKPOINT_DIR, ...)
configs/                 default_hyperparams.yaml, embodiments/, robodojo/ (public X5 geometry tables), LIBERO-Plus contracts
benchmarks/              libero_pro/, libero_plus/, robotwin/, robodojo/ launch scripts
envs/                    Conda / pip environment specs and env.example.sh
tests/                   Pure-CPU Gate 0, static AST compliance, monotone router, harness and engine tests
```

---

## Installation & Quickstart

```bash
git clone https://github.com/SanMumumu/Fermata.git && cd Fermata
cp envs/env.example.sh envs/env.sh && $EDITOR envs/env.sh && source envs/env.sh

# Policy / training environment
conda env create -f envs/policy.yml && conda activate fermata-policy
git clone https://github.com/starVLA/starVLA "$STARVLA_ROOT" && pip install -e "$STARVLA_ROOT"
pip install -e ".[policy,dev]"
```

The primary environment variable is `FERMATA_ROOT` (default: the repository root). For backward
compatibility, every `FERMATA_*` variable also falls back to its legacy `RUA_*` spelling, for
example `RUA_ROOT`.

Simulators install into their own environments (see [`envs/README.md`](envs/README.md)):
RoboTwin 2.0 at `$ROBOTWIN_ROOT`, RoboDojo at `$ROBODOJO_ROOT`, and LIBERO / LIBERO-Pro /
LIBERO-Plus via `envs/libero-requirements.txt` plus the matching `libero` fork.

### Checkpoint Layout (`$CHECKPOINT_DIR`)

```text
$CHECKPOINT_DIR/
  Qwen3-VL-4B-Instruct/                     base VLM
  Qwen3-VL-OFT-RoboTwin2-All/               checkpoints/steps_140000_pytorch_model.pt
  Qwen3-VL-PI-LIBERO-4in1/                  checkpoints/steps_100000_pytorch_model.pt
  robodojo/plan_a_vlact_oft/                checkpoints/steps_100000_pytorch_model.pt
  robodojo/plan_b_wall_oss/                 checkpoint/ + assets/processor/
  sam3/sam3.pt                              open-vocabulary segmentation for `ground`
  depth_anything_v2_small/                  depth_anything_v2_small_traced.pt (RGB-only metric depth)
  code_lora_<suite>/adapter/                trained Code-LoRA adapter
```

No weights, trajectories, logs, or binary artifacts are tracked in this repository.

---

## Gate 0 & Static AST Compliance Self-Checks (Pure CPU)

Run these before every experiment. They need no GPU memory:

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
pytest tests -v
python -m fermata.audit.static_compliance --no-write     # or: fermata-audit --no-write
```

The auditor loads the benchmark task catalogs (50 RoboTwin 2.0 + 42 RoboDojo = 92 tasks) from the
read-only protocol manifests `$DATA_DIR/protocols/dev.json` and
`$FERMATA_VAULT_DIR/configs/robodojo_42tasks_inventory.json`. It then checks that the deployed
policy path (`core`, `backbones`, `adapters`, `harness`, `monitor`, `server`, `training`,
`runtime`) contains **0** hard-coded benchmark task names and **0** privileged simulator
ground-truth reads.

The offline evaluation / data-generation stacks under `fermata/sim/` and
`fermata/libero/{benchmark,evaluation,state_forking}/` are not part of that check, and the report
lists them separately. They score finished rollouts with the simulator's own success oracle, which
is how benchmarks are evaluated.

* `tests/test_embodiments_and_backbones.py` & `tests/test_gate0_zero_drift.py`: check for an exact
  `0.0` drift under `disable_adapter()`.
* `tests/test_zero_hack_and_gt_audit.py` & `tests/test_zero_privilege_ast.py`: check the zero-GT and
  zero-hack policy.
* `tests/test_monotone_router_and_guard.py` & `tests/test_fermata_harness.py`: check the nested
  monotone intervention sets, 2D-DP envelope monotonicity, blake2b rolling-noise determinism and
  RNG isolation, and RGB-only triangulation.

---

## Running Benchmarks

### LIBERO-Pro & LIBERO-Plus (single-arm Franka, `configs/embodiments/franka_libero.yaml`)

```bash
python -m benchmarks.libero_pro.run_counterfactual --num-gpus 4 \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
  --router configs/router_head.example.json \
  --suites libero_spatial libero_goal --init-states 0:50 --output "$RUN_DIR/libero_pro_cf"

python -m benchmarks.libero_pro.run_closed_loop --num-gpus 8 --mode dual \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --init-states 0:50 --output "$RUN_DIR/libero_pro_cl"

python -m benchmarks.libero_plus.run_closed_loop --num-gpus 8 --mode dual \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_libero/adapter" \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --init-states 0:50 --output "$RUN_DIR/libero_plus_cl"
```

Set `FERMATA_LIBERO_MODULE` if your installed fork registers a different Python package name.

### RoboTwin 2.0 (bimanual Aloha-AgileX, `configs/embodiments/aloha_robotwin.yaml`)

```bash
# Optional: RGB-only SAM3 + metric-depth perception server used by the full harness
python -m benchmarks.robotwin.serve_perception --port 20250 --device cuda:0

python -m benchmarks.robotwin.run_counterfactual --num-gpus 4 \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_robotwin/adapter" \
  --router configs/router_head.example.json \
  --init-states 0:100 --output "$RUN_DIR/robotwin_cf"

python -m benchmarks.robotwin.run_closed_loop --num-gpus 4 --mode dual --harness-version full \
  --checkpoint "$CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt" \
  --adapter "$CHECKPOINT_DIR/code_lora_robotwin/adapter" \
  --init-states 0:100 --output "$RUN_DIR/robotwin_cl"
```

`--harness-version` selects `full` (default: metric depth + 3D scene table + 4-hook tool bank),
`lite`, or `core`.

### RoboDojo (Dual ARX-X5, `configs/embodiments/arx_robodojo.yaml`)

```bash
# RGB-only SAM3 + calibrated metric-depth perception (one process per GPU)
python -m benchmarks.robodojo.serve_perception --port 22200

# Single-checkpoint Wall-OSS dual-mode server: ACT flow (blake2b rolling noise) + Code-LoRA agent
python -m benchmarks.robodojo.serve_policy --port 21400 \
  --checkpoint "$CHECKPOINT_DIR/robodojo/plan_b_wall_oss/checkpoint" \
  --processor  "$CHECKPOINT_DIR/robodojo/plan_b_wall_oss/assets/processor" \
  --adapter    "$CHECKPOINT_DIR/code_lora_robodojo/adapter" \
  --router-pkl "$CHECKPOINT_DIR/router_robodojo/mode_router_dojo.pkl"
```

The RoboDojo evaluation client connects to the policy server's msgpack endpoint. The public X5
wrist / link-hull geometry tables are under `configs/robodojo/` and can be overridden with
`FERMATA_ARX_WRIST_TABLE` / `FERMATA_ARX_LINK_HULLS`.

---

## Notes & Data Hygiene

* All paths come from environment variables (`FERMATA_ROOT`, `CHECKPOINT_DIR`, `DATA_DIR`,
  `RUN_DIR`, `FERMATA_VAULT_DIR`, `ROBOTWIN_ROOT`, `ROBODOJO_ROOT`, `SAM3_CHECKPOINT`,
  `DEPTH_ANYTHING_TRACED`). If local weights or frozen protocol manifests are missing, the
  host-dependent tests are skipped.
* No weights, datasets, rollouts, logs, or binary artifacts are tracked in this repository.

## License

[MIT](LICENSE)
