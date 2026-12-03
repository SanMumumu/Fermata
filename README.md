# RUA-DualMode

**One VLA backbone, two modes.** RUA-DualMode turns a released Vision-Language-Action model
(StarVLA Qwen3-VL-OFT) into a single model that can either

* **ACT** — emit native action chunks with the Code-LoRA adapter *disabled* (bit-identical to the
  released VLA, verified by **Gate 0**), or
* **AGENT** — with the same backbone and the Code LoRA *enabled*, write short harness programs
  (`ground` → `grasp_3d` / `place_3d` / `nudge_3d` → `return_act`) that recover from failures
  using only public observations,

and decides *when* to switch with a proprioception-only failure monitor and a learned
**State Forking Router**.

```mermaid
flowchart LR
    O["RGB + language + proprioception"] --> A["ACT mode<br/>(disable_adapter)"]
    A -->|action chunk| S["Simulator / robot"]
    S --> M["Kinematic monitor<br/>(public qpos / EE only)"]
    M -->|trigger + features| R{"State Forking Router"}
    R -->|continue| A
    R -->|switch| G["AGENT mode<br/>(Code LoRA on, same backbone)"]
    G -->|ground / grasp_3d / place_3d / nudge_3d| H["Zero-privilege harness<br/>multi-candidate IK"]
    H --> C["canonical_handoff_reset<br/>(manifold return)"]
    C --> A
```

## Highlights

| Component | Where | What it does |
| --- | --- | --- |
| Single-backbone dual mode | `rua_dualmode/server/` | `model_v2.load_model_v2`, `attach_fresh_code_lora` (LoRA only on LM attention, action head frozen), `act_mode` (`disable_adapter()` gate), `native_forward`, out-of-process `dual_policy_worker` |
| Zero-privilege 3D harness | `rua_dualmode/harness/` | multi-view visual-hull `ground`, `grasp_3d` / `nudge_3d` (v2.1), `place_3d` (v2.2), `press_3d` + LiteHarness (v2.3); multi-candidate IK fallback; loop guards; `canonical_handoff_reset` |
| Failure monitor | `rua_dualmode/monitor/` | `GenericKinematicMonitorV21`: stall / oscillation / repeated-regrasp from proprioception only |
| State Forking Router | `rua_dualmode/router/` | pre-dispatch Agent-minus-ACT advantage (`selector`), RL trigger & online router (`rl_trigger`, `online_router_rl`), Code-LoRA router (`code_recovery_router`) |
| Training | `rua_dualmode/training/` | Code-LoRA SFT/RFT (`fit_code_recovery`, `agent_lora`, `fit_lite`), dataset contracts, selector fitting |
| Benchmarks | `benchmarks/` | simulator-agnostic adapters + two standard experiments for RoboTwin 2.0, LIBERO-Pro, LIBERO-Plus |

## Repository layout

```text
rua_dualmode/            core Python package (pip install -e .)
  server/                dual-mode model, policy factories, RPC worker
  harness/               v2.1 core + v2_2 + v2_3 (latest) tool harness
  monitor/               kinematic + public failure monitors
  router/                State Forking Router and trigger learning
  training/              Code-LoRA SFT / RFT trainers
  sim/robotwin/          RoboTwin 2.0 runtime glue (native executor, replay, observation)
  libero/                LIBERO-Plus reference stack (agent harness, fork / serve services)
  paths.py               all paths resolved from env vars (no machine-specific paths)
benchmarks/
  common/                SimEnvAdapter, five-branch counterfactual + closed-loop engines, multi-GPU CLI
  robotwin/              RoboTwin 2.0 adapter + run_counterfactual.py / run_closed_loop.py
  libero_pro/            LIBERO-Pro  adapter + run_counterfactual.py / run_closed_loop.py
  libero_plus/           LIBERO-Plus adapter + run_counterfactual.py / run_closed_loop.py
configs/                 study / tool catalog / LIBERO-Plus contracts, router head example
envs/                    conda / pip environment specs and env.example.sh
tests/                   Gate 0 zero-drift, zero-privilege AST audit, engine smoke tests
```

## Installation

```bash
git clone https://github.com/SanMumumu/RUA-DualMode.git && cd RUA-DualMode
cp envs/env.example.sh envs/env.sh && $EDITOR envs/env.sh && source envs/env.sh

# policy / training environment (GPU)
conda env create -f envs/policy.yml && conda activate rua-policy
git clone https://github.com/starVLA/starVLA "$STARVLA_ROOT" && pip install -e "$STARVLA_ROOT"
pip install -e ".[policy,dev]"
```

Simulators are installed in their own environments (see [`envs/README.md`](envs/README.md)):
RoboTwin 2.0 at `$ROBOTWIN_ROOT`; LIBERO / LIBERO-Pro / LIBERO-Plus via `envs/libero-requirements.txt`
plus the corresponding `libero` fork.

### Checkpoints

Everything is read from `$CHECKPOINT_DIR` (nothing is downloaded implicitly):

```text
$CHECKPOINT_DIR/
  Qwen3-VL-4B-Instruct/                     base VLM
  Qwen3-VL-OFT-RoboTwin2-All/               StarVLA RoboTwin 2.0 release (checkpoints/steps_140000_pytorch_model.pt)
  Qwen3-VL-OFT-LIBERO-4in1/                 StarVLA LIBERO release (checkpoints/steps_50000_pytorch_model.pt)
  sam3/sam3.pt                              open-vocabulary segmentation for `ground` (gated, optional)
  code_lora_<suite>/adapter/                your trained Code-LoRA adapter (+ manifest.json)
```

## Gate 0: zero-drift and zero-privilege self-checks

Run before every experiment:

```bash
pytest tests -v                                     # CPU: adapter gating, PEFT bit-exactness, AST audit, engine
RUA_GATE0_CHECKPOINT=$CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt \
  pytest tests/test_gate0_zero_drift.py -v          # GPU: real checkpoint, max |ACT(adapter off) - base| == 0
```

* `tests/test_gate0_zero_drift.py`: ACT output with a non-trivial LoRA attached and disabled must equal
  the base output exactly (max abs diff `0.0`); enabling it must change the output; `disable_adapter()`
  must restore the adapter on exit.
* `tests/test_zero_privilege_ast.py`: parses the harness, monitor, router glue and policy factories and
  rejects any access to contacts, object ground-truth poses, success oracles or task specific helpers.

## Experiments

All three simulators expose the **same two entry points** and the same CLI
(`--num-gpus`, `--gpu-ids`, `--checkpoint`, `--adapter`, `--router`, `--tasks`, `--init-states`,
`--seed`, `--agent-budget`, `--agent-rounds`, `--reset-mode`, `--output`). With `--num-gpus N`
the initial states are sharded over N worker processes (one per GPU) and merged into
`<output>/summary.json`; interrupted runs resume automatically.

**Experiment 1: same-state failure-cut five-branch counterfactual.** ACT runs until the monitor
fires; the simulator state is snapshotted and five branches continue from the identical state with
matched budgets:

| Branch | Meaning |
| --- | --- |
| `act_continue` | ACT continues, no intervention |
| `reset_act` | `canonical_handoff_reset` then ACT |
| `fixed_program` | fixed scripted harness program, reset, ACT |
| `agent_act` | Agent mode (Code LoRA) → harness → reset → ACT |
| `router` | State Forking Router chooses `agent_act` or `act_continue` |

**Experiment 2: single-model dual-mode closed loop** (`--mode dual`) vs. ACT only (`--mode act_only`).

### RoboTwin 2.0 (bimanual, SAPIEN)

```bash
python -m benchmarks.robotwin.run_counterfactual --num-gpus 4 \
  --checkpoint $CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt \
  --adapter $CHECKPOINT_DIR/code_lora_robotwin/adapter --router configs/router_head.example.json \
  --tasks hanging_mug open_microwave --init-states 0:100 --output runs/robotwin_cf

python -m benchmarks.robotwin.run_closed_loop --num-gpus 4 --mode dual \
  --checkpoint ... --adapter ... --tasks hanging_mug open_microwave --init-states 0:100 --output runs/robotwin_cl
```

RoboTwin-specific flags: `--setting demo_clean|demo_randomized`, `--seed-offset`, `--step-limit`,
`--harness-version v2_1|v2_3`. Run inside the RoboTwin environment with `RUA_POLICY_PYTHON` pointing
at the policy interpreter.

### LIBERO-Pro and LIBERO-Plus (single-arm Franka, MuJoCo)

```bash
python -m benchmarks.libero_pro.run_counterfactual --num-gpus 4 \
  --checkpoint $CHECKPOINT_DIR/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
  --adapter $CHECKPOINT_DIR/code_lora_libero/adapter \
  --suites libero_spatial libero_goal --init-states 0:50 --output runs/libero_pro_cf

python -m benchmarks.libero_plus.run_closed_loop --num-gpus 8 --mode dual \
  --checkpoint ... --adapter ... --suites libero_spatial libero_object libero_goal libero_10 \
  --init-states 0:50 --output runs/libero_plus_cl
```

Both share `benchmarks/common/libero_mujoco.py:LiberoMujocoAdapter` (bit-exact MuJoCo
snapshot/restore, OSC-pose implementation of the harness tool vocabulary). Pass the perturbation
suite names registered by your installed fork with `--suites`; set `RUA_LIBERO_MODULE` if the fork uses
a different package name; override `make_env` in `benchmarks/libero_pro/adapter.py` or
`benchmarks/libero_plus/adapter.py` for perturbations that need extra constructor arguments.

### Adding a simulator

Subclass `benchmarks.common.adapter.SimEnvAdapter` (reset / public observation / chunk step /
snapshot / restore / agent execution / canonical reset), then reuse
`benchmarks.common.runner.counterfactual_main` and `closed_loop_main`, as in the LIBERO scripts.

## Training

```bash
# Code-LoRA SFT on admitted recovery programs (LIBERO-Plus reference pipeline)
python -m rua_dualmode.training.fit_code_recovery --help
# State Forking Router: pre-dispatch advantage head and online RL trigger
python -m rua_dualmode.router.selector --help
python -m rua_dualmode.router.online_router_rl --help
```

The trainers keep the action head frozen and train `lora_*` parameters only; every saved adapter
records the Gate 0 ACT max error in its `manifest.json`.

## Notes

* Paths are resolved by `rua_dualmode/paths.py` from `RUA_ROOT`, `CHECKPOINT_DIR`, `DATA_DIR`,
  `RUN_DIR` (and `ROBOTWIN_ROOT`, `STARVLA_ROOT`, `CAPTAIN_ROOT`, `VLA_EVAL_ROOT`, `RUA_POLICY_PYTHON`).
* The LIBERO-Plus reference stack in `rua_dualmode/libero/` keeps its original launch-permit
  contracts (`configs/libero_plus/code_only.yaml`); the `benchmarks/` entry points do not need them.
* No weights, datasets, rollouts or logs are part of this repository.

## License

[MIT](LICENSE)
