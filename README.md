# VRP: Vision Pretraining for Efficient Online Reinforcement Learning

[**Project Page**](https://khhung-906.github.io/vrp/) | [**Paper**](https://arxiv.org/pdf/2611.38518) | [**arXiv**](https://arxiv.org/abs/2611.38518)

Kuo-Han Hung\*, Perry Dong\*, Dorsa Sadigh, Chelsea Finn — Stanford University
<sub>\*Equal contribution</sub>

> **Code coming soon.** We are cleaning up the code and will release it here. Star or watch this repository to be notified.

## Overview

**Value Representation Pretraining (VRP)** is a visual representation pretraining method for online RL. VRP combines TD learning with an action-contrastive loss to learn representations that capture task progress and how each action changes the expected future return — information the critic needs during fine-tuning. Before online RL, VRP transfers only the pretrained visual encoder (and, for EXPO, the critic's first layer); the rest of the agent is reinitialized and the online algorithm is unchanged.

- With off-policy **EXPO**, VRP improves sample efficiency over a randomly initialized encoder by **2.08×** across 3 robomimic and 15 RLBench tasks, while imitation learning, time-contrastive learning, and DINOv2 encoders provide little to no improvement.
- With on-policy **PPO**, VRP raises the average robomimic success rate from **86.4% to 96.8%** over random initialization.

## Planned release

- [ ] VRP offline pretraining (TD + action-contrastive objective)
- [ ] Online RL fine-tuning with EXPO and PPO
- [ ] robomimic and RLBench environment setup and demonstration data
- [ ] Pretrained checkpoints

## Citation

```bibtex
@article{hung2026vrp,
  title   = {Vision Pretraining for Efficient Online Reinforcement Learning},
  author  = {Hung, Kuo-Han and Dong, Perry and Sadigh, Dorsa and Finn, Chelsea},
  journal = {arXiv preprint arXiv:2611.38518},
  year    = {2026}
}
```
