#!/usr/bin/env python3
import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def sample(points, count, seed):
    if len(points) <= count:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), size=count, replace=False)]


def equal_axes(ax, ref):
    mins = ref.min(axis=0)
    maxs = ref.max(axis=0)
    center = (mins + maxs) * 0.5
    radius = (maxs - mins).max() * 0.55
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-62)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/mnt/datasets/BuildingWorld_Backup/PU-Ray_generated/BuildingWorld_Calgary_Voxel_128_512/val_pointcloud/voxel_128_to_512")
    parser.add_argument("--pred-root", default=str(REPO_ROOT / "output" / "val_two_scene_full_official"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "val_two_scene_validation"))
    parser.add_argument("--scene-ids", default="100231,10101")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    pred_root = Path(args.pred_root)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = [x.strip() for x in args.scene_ids.split(",") if x.strip()]
    pred_paths = [pred_root / f"{sid}.xyz" for sid in scene_ids]

    while args.wait and not all(path.exists() and path.stat().st_size > 0 for path in pred_paths):
        missing = [str(path) for path in pred_paths if not path.exists() or path.stat().st_size == 0]
        print(f"Waiting for predictions: {missing}", flush=True)
        time.sleep(args.poll_seconds)

    rows = []
    fig = plt.figure(figsize=(13.5, 7.8), dpi=180)
    for row_idx, scene_id in enumerate(scene_ids):
        input_points = np.load(data_root / "input_voxel_128" / f"{scene_id}.npy")[:, :3]
        gt_points = np.load(data_root / "gt_voxel_512" / f"{scene_id}.npy")[:, :3]
        pred_points = np.loadtxt(pred_root / f"{scene_id}.xyz")[:, :3]
        ref = np.concatenate([input_points, gt_points], axis=0)
        plots = [
            (sample(input_points, 30000, row_idx), "Input 128", "#2b7bba"),
            (sample(pred_points, 60000, row_idx + 10), "Full Output", "#d15c2f"),
            (sample(gt_points, 60000, row_idx + 20), "GT 512", "#303030"),
        ]
        for col_idx, (points, title, color) in enumerate(plots):
            ax = fig.add_subplot(len(scene_ids), 3, row_idx * 3 + col_idx + 1, projection="3d")
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.25 if len(points) > 20000 else 0.7, c=color, alpha=0.88, linewidths=0)
            equal_axes(ax, ref)
            ax.set_title(f"{scene_id} - {title}", fontsize=10)
        rows.append(
            {
                "scene_id": scene_id,
                "input_points": len(input_points),
                "pred_points": len(pred_points),
                "gt_points": len(gt_points),
                "input_min": " ".join(f"{x:.6f}" for x in input_points.min(axis=0)),
                "input_max": " ".join(f"{x:.6f}" for x in input_points.max(axis=0)),
                "pred_min": " ".join(f"{x:.6f}" for x in pred_points.min(axis=0)),
                "pred_max": " ".join(f"{x:.6f}" for x in pred_points.max(axis=0)),
                "gt_min": " ".join(f"{x:.6f}" for x in gt_points.min(axis=0)),
                "gt_max": " ".join(f"{x:.6f}" for x in gt_points.max(axis=0)),
            }
        )

    fig.tight_layout(pad=0.7)
    fig_path = fig_dir / "val_100231_10101_full_official_input_pred_gt.png"
    fig.savefig(fig_path)
    plt.close(fig)

    metrics_path = out_dir / "full_official_metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"figure={fig_path}", flush=True)
    print(f"metrics={metrics_path}", flush=True)


if __name__ == "__main__":
    main()
