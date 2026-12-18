# LIBERO Simulation Pipeline

This directory implements the ManiCycle LIBERO simulation workflow across the task set configured in [configs/libero_tasks.json](configs/libero_tasks.json).

## Components

- `libero_env.py`: Single-process LIBERO joint-position wrapper (20 Hz, 8D absolute joint + physical jaw opening targets, `agentview` + `robot0_eye_in_hand` RGB-D observations).
- `robot_ik.py`: Bounded Panda resolved-rate inverse kinematics.
- `collect_demos.py`: Staged object-relative teacher and reset demonstration collector with trajectory verification admission.
- `train_act.py`: Trains ACT from verified demonstrations and supports DAgger fine-tuning from a frozen parent checkpoint via `--init-checkpoint`.
- `evaluate_act.py`: Runs fixed-horizon (600-step) closed-loop rollouts, optionally saves decoder features for WSP, and computes paired comparisons via `--compare-with`.
- `run_wsp.py`: Fits a guarded linear action-head edit from recorded failure and guard traces, writes the edited checkpoint, and verifies the linear replay prediction.

## Example Workflow

1. Sync dependencies with `uv` and install LIBERO into the environment:
   ```bash
   uv sync --extra train --extra sim
   uv pip install -e /path/to/LIBERO
   ```
2. Collect verified initial demonstrations on development starts:
   ```bash
   uv run python -m simulation.collect_demos --suite libero_spatial --task-index 8 \
     --initial-ids 0 1 2 3 4 5 --object-body akita_black_bowl_1_main \
     --target-body plate_1_main --output outputs/s08/demos_r0
   ```
3. Train the initial ACT policy:
   ```bash
   uv run python -m simulation.train_act --data outputs/s08/demos_r0 --output outputs/s08/act_init
   ```
4. Evaluate on development starts and archive traces for diagnosis:
   ```bash
   uv run python -m simulation.evaluate_act --suite libero_spatial --task-index 8 \
     --checkpoint outputs/s08/act_init/best.pt --initial-ids 0 1 2 3 4 5 \
     --output outputs/s08/eval_init --save-traces
   ```
5. Improve the policy via either **WSP** (`uv run python -m simulation.run_wsp`) or **DAgger fine-tuning** (`uv run python -m simulation.train_act --init-checkpoint ... --data demos_r0 demos_corr`), then compare parent vs. candidate on paired starts with `uv run python -m simulation.evaluate_act --compare-with`.
