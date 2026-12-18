"""Closed-loop LIBERO ACT evaluation and paired checkpoint comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from manicycle.data.dataset import NormalizationStats
from manicycle.eval.protocol import RolloutResult, compare_paired_rollouts
from manicycle.policy.act import ACTConfig, ACTPolicy, ActShape, normalize_rgb_images
from manicycle.policy.chunks import ACTChunkCursor
from simulation.libero_env import CAMERAS, CONTROL_DT_S, LiberoJointEnv


def load_policy(checkpoint_path: Path, device: str) -> tuple[ACTPolicy, NormalizationStats, ACTConfig]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ACTConfig(**ckpt["model_config"])
    shape_dict = ckpt.get("shape", {"state_dim": 8, "action_dim": 8, "num_cameras": 2})
    policy = ACTPolicy(config, ActShape(**shape_dict))
    policy.load_state_dict(ckpt["model"])
    policy.to(device).eval()
    stats = NormalizationStats.from_dict(ckpt["stats"])
    return policy, stats, config


@torch.inference_mode()
def run_episode(
    env: LiberoJointEnv,
    policy: ACTPolicy,
    stats: NormalizationStats,
    config: ACTConfig,
    initial_id: int,
    *,
    horizon: int = 600,
    execute_steps: int = 32,
    inference_every: int = 4,
    temporal_agg_decay: float = 0.01,
    device: str = "cpu",
    save_trace_dir: Path | None = None,
) -> RolloutResult:
    """Execute one fixed-horizon closed-loop ACT rollout and optionally archive WSP traces."""
    obs = env.reset(initial_id)
    cursor = ACTChunkCursor(
        n_action_steps=execute_steps,
        query_dt_s=CONTROL_DT_S,
        temporal_agg_decay=temporal_agg_decay,
    )
    use_amp = device.startswith("cuda")
    first_success: int | None = None
    request_id = 0
    saved_features: list[np.ndarray] = []
    action_log: list[dict] = []

    for step in range(horizon):
        if step % inference_every == 0:
            frames = np.stack(
                [
                    np.asarray(
                        Image.fromarray(obs.rgb[cam]).resize((config.image_width, config.image_height)),
                        dtype=np.uint8,
                    )
                    for cam in CAMERAS
                ],
                axis=0,
            )
            img_t = normalize_rgb_images(frames[None], device=device)
            state_norm = (obs.state.astype(np.float32) - stats.state_mean) / stats.state_std
            state_t = torch.as_tensor(state_norm[None], device=device, dtype=torch.float32)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                features = policy.extract_decoder_features(img_t, state_t)
                norm_chunk = policy.action_head(features)[0].float().cpu().numpy()
            phys_chunk = norm_chunk * stats.action_std + stats.action_mean
            cursor.add(request_id, obs.time_s, phys_chunk)
            if save_trace_dir is not None:
                saved_features.append(features[0].float().cpu().numpy())
            request_id += 1

        action, timing = cursor.sample(obs.time_s)
        obs, applied, success = env.step(action)
        if success and first_success is None:
            first_success = step + 1
        if save_trace_dir is not None:
            action_log.append(
                {
                    "step": step,
                    "time_s": round(obs.time_s, 4),
                    "predicted_action": action.tolist(),
                    "applied_action": applied.tolist(),
                    "timing": timing,
                }
            )

    result = RolloutResult(
        start_id=initial_id,
        checkpoint_id="policy",
        unaided_success=first_success is not None,
        steps=horizon,
        first_success_step=first_success,
    )
    if save_trace_dir is not None:
        ep_dir = save_trace_dir / f"init_{initial_id:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        np.save(ep_dir / "head_features.npy", np.asarray(saved_features, dtype=np.float32))
        (ep_dir / "actions.json").write_text(json.dumps(action_log))
        (ep_dir / "result.json").write_text(
            json.dumps(
                {
                    "initial_id": initial_id,
                    "success": result.unaided_success,
                    "first_success_step": first_success,
                    "steps": horizon,
                },
                indent=2,
            )
            + "\n"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-index", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--compare-with", type=Path, help="Optional parent checkpoint for paired comparison")
    parser.add_argument("--initial-ids", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-traces", action="store_true", help="Archive decoder features for WSP diagnosis")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    policy, stats, config = load_policy(args.checkpoint, args.device)
    trace_dir = (args.output / "traces") if args.save_traces else None

    with LiberoJointEnv(args.suite, args.task_index, horizon=args.horizon) as env:
        cand_results = [
            run_episode(env, policy, stats, config, init_id, horizon=args.horizon, device=args.device, save_trace_dir=trace_dir)
            for init_id in args.initial_ids
        ]
        summary = {
            "checkpoint": str(args.checkpoint),
            "successes": sum(int(r.unaided_success) for r in cand_results),
            "total": len(cand_results),
            "success_rate": round(sum(int(r.unaided_success) for r in cand_results) / max(1, len(cand_results)), 4),
            "trials": [
                {"initial_id": r.start_id, "success": r.unaided_success, "first_success_step": r.first_success_step}
                for r in cand_results
            ],
        }
        if args.compare_with is not None:
            parent_policy, parent_stats, parent_config = load_policy(args.compare_with, args.device)
            parent_results = [
                run_episode(env, parent_policy, parent_stats, parent_config, init_id, horizon=args.horizon, device=args.device)
                for init_id in args.initial_ids
            ]
            summary["paired_comparison"] = compare_paired_rollouts(parent_results, cand_results).to_dict()

    (args.output / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
