# ManiCycle

**Closing the Loop on Policy Self-Improvement with Weight Editing**

ManiCycle is an autonomous manipulation framework that develops task and reset programs, screens trajectories in a digital twin, collects verified demonstrations, trains an Action Chunking Transformer (ACT), diagnoses closed-loop rollout failures, and improves policies through either targeted DAgger fine-tuning or direct weight-space programming (WSP).

This repository provides the core ManiCycle framework and reference workflows without raw demonstrations, trained checkpoints, or workstation-specific calibrations.

## Repository Structure

| Area | Module | Summary |
| --- | --- | --- |
| Real-to-Sim & Pose | [manicycle/twin](manicycle/twin/screening.py), [manicycle/perception](manicycle/perception/foundationpose.py) | Digital twin tabletop/obstacle/inter-arm clearance screening and FoundationPose RGB-D 6D pose transforms ($`{}^{W}T_{O} = {}^{W}T_{C}\,{}^{C}T_{O}`$). |
| Data & Policy | [manicycle/data](manicycle/data/dataset.py), [manicycle/policy](manicycle/policy/act.py) | Verified demonstration admission, episode-grouped splits, boundary-masked chunks, unified 64-step ACT with offset-weighted L1 loss, and temporal aggregation ([chunks.py](manicycle/policy/chunks.py)). |
| Policy Improvement & Eval | [manicycle/wsp](manicycle/wsp/editor.py), [manicycle/eval](manicycle/eval/protocol.py), [manicycle/agent](manicycle/agent/cycle.py) | DAgger dataset aggregation, guarded linear action-head WSP editing and offline replay checks, paired ΔS evaluation, and reference autonomous cycle orchestrator. |
| Simulation (LIBERO) | [simulation/](simulation/README.md) | Multi-task LIBERO configuration, single-process joint-position wrapper, bounded Panda IK, demo collection, ACT training/fine-tuning, closed-loop evaluation, and WSP editing. |
| Hardware | [hardware/](hardware/README.md) | Dual xArm7 control, G2 gripper transitions, cup handover (16D, 3 views), bowl placement (8D, 2 views), and LeRobot SO-101 coin insertion (6D, 1 view, 10 Hz with 40-step overlap). |

## Quick Start

This project uses [uv](https://docs.astral.sh/uv/) for dependency management (Python 3.12 via [.python-version](.python-version)).

Create the base environment (NumPy and test tools for offline tests and WSP math):

```bash
uv sync
```

Install optional extras for training (`torch`, `torchvision`, `pillow`), simulation (`scipy`), vision (`opencv-python`, `trimesh`), or hardware (`opencv-python`, `scipy`):

```bash
uv sync --extra train --extra sim --extra hardware
```

Run the offline test suite (no GPU, robot hardware, or Git checkout required):

```bash
uv run python -m unittest discover -s tests -v
```

## Simulation and Hardware Setup

- See [simulation/README.md](simulation/README.md) for LIBERO environment setup, demonstration collection, ACT training/DAgger fine-tuning, evaluation, and WSP editing.
- See [hardware/README.md](hardware/README.md) for dual xArm7 (cup handover and bowl placement) and LeRobot SO-101 (coin insertion) setup and physical safety precautions.

## Citation

```bibtex
@article{2026manicycle,
  title         = {{ManiCycle}: Closing the Loop on Policy Self-Improvement with Weight Editing},
  author        = {Jiang, Guangqi and Qu, Guanxing and Wang, Ningyue and Chen, Mengyu and
                   Jia, Jia and Xu, Huazhe and Zou, Xueyan},
  journal       = {arXiv preprint arXiv:2612.30834},
  year          = {2026},
  eprint        = {2612.30834},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.30834}
}
```
