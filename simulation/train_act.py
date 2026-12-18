"""Train or DAgger-fine-tune an ACT visuomotor policy."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from manicycle.data.dataset import (
    NormalizationStats,
    TrajectoryRecord,
    compute_normalization_stats,
    sample_action_chunk,
    split_by_group,
)
from manicycle.policy.act import ACTConfig, ACTPolicy, ActShape, normalize_rgb_images


def load_admitted_episodes(dataset_dirs: list[Path]) -> list[tuple[TrajectoryRecord, np.ndarray]]:
    """Load all admitted episodes (`episode.json` with `admitted=True`) from one or more directories."""
    loaded: list[tuple[TrajectoryRecord, np.ndarray]] = []
    seen: set[str] = set()
    for root in dataset_dirs:
        for meta_path in sorted(root.glob("*/episode.json")):
            meta = json.loads(meta_path.read_text())
            if not meta.get("admitted", False):
                continue
            ep_id = str(meta["episode_id"])
            if ep_id in seen:
                continue
            seen.add(ep_id)
            ep_dir = meta_path.parent
            traj = np.load(ep_dir / "trajectory.npz", allow_pickle=False)
            rgb = np.load(ep_dir / "rgb.npz", allow_pickle=False)["rgb"]
            record = TrajectoryRecord(
                episode_id=ep_id,
                group_id=str(meta.get("group_id", ep_id)),
                states=traj["state"],
                actions=traj["action"],
                timestamps_s=traj["time_s"],
                task_success=bool(meta.get("task_success", True)),
            )
            loaded.append((record, rgb))
    return loaded


def sample_batch(
    episodes: list[tuple[TrajectoryRecord, np.ndarray]],
    stats: NormalizationStats,
    batch_size: int,
    chunk_size: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images_list, states_list, actions_list, pads_list = [], [], [], []
    for _ in range(batch_size):
        record, rgb = episodes[int(rng.integers(len(episodes)))]
        t = int(rng.integers(record.num_steps))
        state, action_chunk, is_pad = sample_action_chunk(record, t, chunk_size, stats)
        images_list.append(rgb[t])
        states_list.append(state)
        actions_list.append(action_chunk)
        pads_list.append(is_pad)

    images = normalize_rgb_images(np.stack(images_list, axis=0), device=device)
    states = torch.as_tensor(np.stack(states_list, axis=0), device=device, dtype=torch.float32)
    actions = torch.as_tensor(np.stack(actions_list, axis=0), device=device, dtype=torch.float32)
    is_pad = torch.as_tensor(np.stack(pads_list, axis=0), device=device, dtype=torch.bool)
    return images, states, actions, is_pad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="One or more demonstration directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, help="Optional parent checkpoint for DAgger fine-tuning")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--backbone", default="dinov2_vits14")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    all_items = load_admitted_episodes(args.data)
    if len(all_items) < 2:
        raise RuntimeError(f"Need at least 2 admitted episodes to train, found {len(all_items)}")

    by_id = {rec.episode_id: rgb for rec, rgb in all_items}
    train_recs, val_recs = split_by_group([rec for rec, _ in all_items], val_fraction=args.val_fraction, seed=args.seed)
    train_items = [(rec, by_id[rec.episode_id]) for rec in train_recs]
    val_items = [(rec, by_id[rec.episode_id]) for rec in val_recs]

    parent = None
    if args.init_checkpoint is not None:
        parent = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        config = ACTConfig(**parent["model_config"])
        stats = NormalizationStats.from_dict(parent["stats"])
    else:
        config = ACTConfig(chunk_size=args.chunk_size, backbone=args.backbone)
        stats = compute_normalization_stats(train_recs)

    sample_rec, sample_rgb = train_items[0]
    shape = ActShape(
        state_dim=int(sample_rec.states.shape[-1]),
        action_dim=int(sample_rec.actions.shape[-1]),
        num_cameras=int(sample_rgb.shape[1]),
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    policy = ACTPolicy(config, shape)
    if parent is not None:
        policy.load_state_dict(parent["model"])
    policy.to(args.device)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    best_val = float("inf")
    use_amp = args.device.startswith("cuda")

    for step in range(1, args.steps + 1):
        policy.train()
        images, states, actions, is_pad = sample_batch(
            train_items, stats, args.batch_size, config.chunk_size, rng, args.device
        )
        warmup = min(500, max(50, args.steps // 10))
        if step < warmup:
            lr_scale = step / warmup
        else:
            frac = (step - warmup) / max(1, args.steps - warmup)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        optimizer.param_groups[0]["lr"] = args.lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            losses = policy(images, states, actions, is_pad)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(float(losses["loss"].detach()), 5),
                        "l1": round(float(losses["l1"].detach()), 5),
                        "kl": round(float(losses["kl"].detach()), 5),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

        if step % 500 == 0 or step == args.steps:
            policy.eval()
            val_errors = []
            vrng = np.random.default_rng(args.seed + 1)
            with torch.inference_mode():
                for _ in range(8):
                    v_img, v_state, v_act, v_pad = sample_batch(val_items, stats, 16, config.chunk_size, vrng, args.device)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        pred = policy(v_img, v_state)
                    valid = (~v_pad).unsqueeze(-1).expand_as(pred)
                    val_errors.append(float((pred.float() - v_act).abs()[valid].mean()))
            val_l1 = float(np.mean(val_errors))
            ckpt = {
                "model": policy.state_dict(),
                "model_config": config.to_dict(),
                "shape": {"state_dim": shape.state_dim, "action_dim": shape.action_dim, "num_cameras": shape.num_cameras},
                "stats": stats.to_dict(),
                "step": step,
                "validation_l1": val_l1,
            }
            torch.save(ckpt, args.output / "last.pt")
            if val_l1 < best_val:
                best_val = val_l1
                torch.save(ckpt, args.output / "best.pt")
            print(json.dumps({"step": step, "validation_l1": round(val_l1, 5), "best_val_l1": round(best_val, 5)}), flush=True)


if __name__ == "__main__":
    main()
