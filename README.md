# Vision Pretraining for Efficient Online Reinforcement Learning

**Kuo-Han Hung\*, Perry Dong\*, Dorsa Sadigh, Chelsea Finn** · Stanford University · \*equal contribution

[Paper](https://arxiv.org/abs/2611.38518) · [Website](https://khhung-906.github.io/vrp/)

![Overview of VRP](assets/overview.png)

## Overview

Pretrained visual encoders, from general-purpose vision models or from imitation learning, often do
not help vision-based online RL: they do about as well as a randomly initialized encoder, or worse.
**Value Representation Pretraining (VRP)** pretrains the encoder offline on demonstrations, with TD
learning and an action-contrastive loss. The encoder then captures task progress and how each action
changes the expected return, which is the information the critic needs during fine-tuning. The visual
encoder and the critic's first layer initialize online RL, and everything else starts fresh. With the
off-policy algorithm EXPO, VRP improves sample efficiency over a randomly initialized encoder by 2.08x
across 3 robomimic and 15 RLBench tasks.

This repository trains, on robomimic:

| | |
|---|---|
| **VRP** pretraining (ours) | `vrp/agents/offline/pixel_vrp.py` |
| **BC** pretraining, the imitation-learning baseline: a diffusion policy | `vrp/agents/offline/pixel_bc.py` |
| online **EXPO** from a VRP, BC or randomly initialized encoder | `vrp/agents/sac/pixel_expo.py` |

## Installation

You need Linux, an NVIDIA GPU with CUDA 12 and its EGL driver, Python 3.10 and
[uv](https://docs.astral.sh/uv/). Every frame is rendered on the GPU.
`egl-probe` builds from source, so `cmake` and the EGL headers (`libegl-dev`) must be installed too.

From the repository root:

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install --no-deps --index-strategy unsafe-best-match -r requirements.txt
wandb login   # or: export WANDB_MODE=offline
```

`requirements.txt` pins every package the code uses. `--no-deps` keeps robomimic and robosuite from
pulling in their own training and GUI dependencies, which this code does not need.

## Running experiments

Four scripts in `scripts/robomimic/` run every task:

| script | what it runs |
|---|---|
| `prepare_data.sh <task>` | builds the task's demos |
| `pretrain_vrp.sh <task> [seed]` | **VRP** (ours): 300k offline updates on the demos |
| `pretrain_bc.sh <task> [seed]` | **BC**: a diffusion policy, 300k steps on the demos |
| `online_expo.sh <task> <scratch\|vrp\|bc> [seed]` | online **EXPO** from a random encoder (`scratch`), or from the VRP or BC run with the same seed |

Pretrained encoders are not released, so run the pretraining script before online EXPO from VRP or BC.
The paper reports seeds 1, 2 and 3 of every task.

```bash
TASK=square   # lift | can | square
SEED=1

bash scripts/robomimic/prepare_data.sh $TASK

# Ours: VRP pretraining, then online EXPO
bash scripts/robomimic/pretrain_vrp.sh $TASK $SEED
bash scripts/robomimic/online_expo.sh  $TASK vrp $SEED

# Baseline: BC pretraining, then online EXPO
bash scripts/robomimic/pretrain_bc.sh  $TASK $SEED
bash scripts/robomimic/online_expo.sh  $TASK bc $SEED

# Baseline: online EXPO from a randomly initialized encoder
bash scripts/robomimic/online_expo.sh  $TASK scratch $SEED
```

`prepare_data.sh` downloads the robomimic v1.4.1 demos and renders the paper's fixed subset of them
(`scripts/robomimic/subsets/`) at 84x84 from the agentview and wrist cameras.

| task | demos | online steps |
|---|---|---|
| `lift` | 5 proficient-human (PH) | 50k |
| `can` | 100 multi-human (MH) | 200k |
| `square` | 200 proficient-human (PH) | 300k |

Render the demos on the kind of GPU and NVIDIA driver you train on. Online and evaluation frames must
match the demos byte for byte, so every training script first re-renders a few demo frames and stops if
they differ. To train on another GPU or driver, render the demos there into a new directory and run
every step with it: `export DATA_DIR=data/other_gpu` before the commands above.

### Tests

```bash
JAX_PLATFORMS=cpu python -m unittest discover tests   # learners, donor loading, replay buffer, demos, launchers
bash tests/gpu_smoke.sh             # every step above on lift with tiny budgets, on the GPU
```

## Citation

```bibtex
@article{hung2026vrp,
  title   = {Vision Pretraining for Efficient Online Reinforcement Learning},
  author  = {Hung, Kuo-Han and Dong, Perry and Sadigh, Dorsa and Finn, Chelsea},
  journal = {arXiv preprint arXiv:2611.38518},
  year    = {2026}
}
```

This code builds on [RLPD](https://github.com/ikostrikov/rlpd), EXPO,
[robomimic](https://github.com/ARISE-Initiative/robomimic) and
[robosuite](https://github.com/ARISE-Initiative/robosuite).
