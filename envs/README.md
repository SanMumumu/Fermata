# Environments

Fermata separates the **policy** interpreter (StarVLA + PEFT, GPU) from the **simulator**
interpreters (RoboTwin 2.0 / LIBERO-family). Each benchmark process talks to the policy either
in-process (LIBERO) or through `fermata.server.dual_policy_worker` (RoboTwin), whose
interpreter is selected with `FERMATA_POLICY_PYTHON`.

| File | Purpose |
| --- | --- |
| `policy.yml` | conda env for StarVLA (Qwen3-VL) + Code LoRA training / serving |
| `robotwin.yml` | conda env for RoboTwin 2.0 (SAPIEN) |
| `libero-requirements.txt` | pinned pip set for LIBERO / LIBERO-Pro / LIBERO-Plus (Python 3.10) |
| `env.example.sh` | all environment variables used by the code base |

```bash
conda env create -f envs/policy.yml   && conda activate fermata-policy   && pip install -e ".[policy,dev]"
conda env create -f envs/robotwin.yml && conda activate fermata-robotwin && pip install -e ".[robotwin]"
python3.10 -m venv .venv-libero && . .venv-libero/bin/activate && pip install -r envs/libero-requirements.txt && pip install -e ".[libero]"
```
