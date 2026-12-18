# Hardware Interfaces and Task Workflows

This directory provides the physical robot control interfaces, digital twin clearance checks, ACT deployment runners, and weight-space programming (WSP) editing entrypoints for supported hardware tasks.

> **Physical safety notice:** Before running any live motion on a workstation, commission and calibrate your robot, verify joint limits, collision geometry, camera extrinsics, and emergency stop controls under supervision. Never treat example IP addresses (`192.0.2.x`) or example config files as station calibrations.

## Environment Setup

Sync hardware and policy dependencies with `uv`, then add the robot SDK for your platform (`xarm-python-sdk` for xArm7, `lerobot` for SO-101):

```bash
uv sync --extra hardware --extra train --extra vision
```

## Dual xArm7 (`hardware/xarm/`)

- `arm.py`: Thread-safe `RealXArm7` joint-position/velocity controller with bounded servo ramping and G2 gripper support.
- `gripper.py`: `BinaryG2Control` hysteresis and stationary-arm gating for calibrated G2 open/close transitions.
- `deploy_act.py`: Unified `XArmACTDeployer` supporting both bimanual cup handover (16D actions, 3 RGB views: external + two wrists, 64-step chunks at 30 Hz) and single-arm bowl placement (8D actions, 2 RGB views: overhead + active wrist).
- `handover.py`: Digital twin bimanual clearance check (`screen_handover_trajectories`) and WSP edit targeting the giving gripper output row (`edit_handover_gripper_head`).
- `bowl.py`: Digital twin clearance check (`screen_bowl_trajectory`) and guarded multi-row WSP edit (`edit_bowl_action_head`).

## LeRobot SO-101 (`hardware/so101/`)

- `arm.py`: Bounded joint-space interface over LeRobot's `SO101Follower`.
- `camera.py`: OpenCV chessboard pinhole intrinsics and base-to-camera extrinsics calibration.
- `guard.py`: Minimal physical guard checking finite actions, joint soft limits, and motor currents.
- `coin_insertion.py`: 10 Hz ACT runner averaging up to 40 overlapping predictions (`CoinInsertionPolicyRunner`, 6D actions, 1 RGB view) and WSP action-head editor (`edit_coin_insertion_head`).
