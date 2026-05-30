#!/usr/bin/env python3
import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "models" / "buildingworld_open3d_qcache_q256_gpu45.pt"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "val_two_scene_fast_validation"


def add_scripts_to_path():
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))


def sample_points(points, count, seed):
    if len(points) <= count:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), size=count, replace=False)]


def equal_axes(ax, points):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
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


def scatter(ax, points, color, size):
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=size, c=color, alpha=0.86, linewidths=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/mnt/datasets/BuildingWorld_Backup/PU-Ray_generated/BuildingWorld_Calgary_Voxel_128_512/val_pointcloud/voxel_128_to_512")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--scene-ids", default="100231,10101")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--patch-k", type=int, default=16)
    parser.add_argument("--query-k", type=int, default=10)
    parser.add_argument("--num-op", type=int, default=256)
    parser.add_argument("--marching-steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--query-chunk-size", type=int, default=262144)
    parser.add_argument("--knn-workers", type=int, default=8)
    parser.add_argument("--op-mode", choices=["generated", "input", "random", "stride"], default="generated")
    parser.add_argument("--plot-points", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    add_scripts_to_path()
    import pu_ray_fast

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.manual_seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "pred"
    fig_dir = out_dir / "figures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    model = pu_ray_fast.load_model(args.model, device, args.marching_steps)
    rows = []
    plot_payload = []

    scene_ids = [item.strip() for item in args.scene_ids.split(",") if item.strip()]
    for scene_idx, scene_id in enumerate(scene_ids):
        input_path = Path(args.data_root) / "input_voxel_128" / f"{scene_id}.npy"
        gt_path = Path(args.data_root) / "gt_voxel_512" / f"{scene_id}.npy"
        input_points = np.load(input_path)[:, :3].astype(np.float64)
        gt_points = np.load(gt_path)[:, :3].astype(np.float64)

        start = time.perf_counter()
        output_points, timings = pu_ray_fast.infer_points(model, device, input_points, args, args.seed + scene_idx)
        total_seconds = time.perf_counter() - start

        np.save(pred_dir / f"{scene_id}_fast_r{args.r}.npy", output_points.astype(np.float32))
        pu_ray_fast.write_xyz(pred_dir / f"{scene_id}_fast_r{args.r}.xyz", output_points)

        row = {
            "scene_id": scene_id,
            "input_points": len(input_points),
            "gt_points": len(gt_points),
            "output_points": len(output_points),
            "query_points": timings["query_points"],
            "total_seconds": f"{total_seconds:.6f}",
            "query_seconds": f"{timings['query_seconds']:.6f}",
            "op_seconds": f"{timings['op_seconds']:.6f}",
            "knn_seconds": f"{timings['knn_seconds']:.6f}",
            "forward_seconds": f"{timings['forward_seconds']:.6f}",
        }
        rows.append(row)

        ref = np.concatenate([input_points, gt_points], axis=0)
        plot_payload.append(
            (
                scene_id,
                sample_points(input_points, args.plot_points, args.seed + 100 + scene_idx),
                sample_points(output_points, args.plot_points, args.seed + 200 + scene_idx),
                sample_points(gt_points, args.plot_points, args.seed + 300 + scene_idx),
                ref,
            )
        )
        print(row, flush=True)

    metrics_path = out_dir / "metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(13.5, 7.8), dpi=180)
    titles = ["Input 128", "Fast Output", "GT 512"]
    colors = ["#2b7bba", "#d15c2f", "#303030"]
    for r_idx, (scene_id, input_plot, pred_plot, gt_plot, ref) in enumerate(plot_payload):
        for c_idx, (points, title, color) in enumerate(
            [(input_plot, titles[0], colors[0]), (pred_plot, titles[1], colors[1]), (gt_plot, titles[2], colors[2])]
        ):
            ax = fig.add_subplot(len(plot_payload), 3, r_idx * 3 + c_idx + 1, projection="3d")
            scatter(ax, points, color, 0.18 if len(points) > 50000 else 0.45)
            equal_axes(ax, ref)
            ax.set_title(f"{scene_id} - {title}", fontsize=10)
    fig.tight_layout(pad=0.7)
    fig_path = fig_dir / "val_100231_10101_fast_input_pred_gt.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print(f"figure={fig_path}", flush=True)
    print(f"metrics={metrics_path}", flush=True)


if __name__ == "__main__":
    main()
