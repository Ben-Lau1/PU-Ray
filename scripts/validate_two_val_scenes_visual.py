#!/usr/bin/env python3
import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "models" / "buildingworld_open3d_qcache_q256_gpu45.pt"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "val_two_scene_validation"


def add_repo(repo):
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def load_model(model_path, device, steps):
    from pu_ray.models import PUray

    model = PUray(device=device, steps=steps).to(device)
    state = torch.load(model_path, map_location="cpu")
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    clean = OrderedDict()
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        clean[key] = value
    model.load_state_dict(clean)
    model.eval()
    return model.double().to(device)


def sample_points(points, count, seed):
    if len(points) <= count:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=count, replace=False)
    return points[idx]


def run_one_pass(model, input_points, device, args, seed):
    from pu_ray.utils import UpsampleData

    input_tensor = torch.tensor(input_points, dtype=torch.double)
    dataset = UpsampleData(
        input_tensor,
        patch_k=args.patch_k,
        query_k=args.query_k,
        output_size=len(input_points) * args.r,
        device=device,
        num_op=args.num_op,
        real_scanned=False,
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    outputs = []
    with torch.no_grad():
        for query, knn_coords, op_pos, scaling_factor in loader:
            _, _, _, _, cumulative_depth, epsilon = model(knn_coords, query.to(device))
            output = query * (cumulative_depth + epsilon)
            output = output * scaling_factor.squeeze(1)
            output = output + op_pos
            outputs.append(output.detach().cpu().numpy())
    if outputs:
        pred = np.concatenate(outputs, axis=0)
        return np.concatenate([input_points, pred], axis=0), pred
    return input_points, np.empty((0, 3), dtype=np.float64)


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
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=size, c=color, alpha=0.88, linewidths=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=str(REPO_ROOT))
    parser.add_argument("--data-root", default="/mnt/datasets/BuildingWorld_Backup/PU-Ray_generated/BuildingWorld_Calgary_Voxel_128_512/val_pointcloud/voxel_128_to_512")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--scene-ids", default="100231,10101")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--subset-points", type=int, default=2048)
    parser.add_argument("--plot-gt-points", type=int, default=60000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--patch-k", type=int, default=16)
    parser.add_argument("--query-k", type=int, default=10)
    parser.add_argument("--num-op", type=int, default=256)
    parser.add_argument("--marching-steps", type=int, default=6)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    add_repo(args.repo)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "pred_xyz"
    fig_dir = out_dir / "figures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model, device, args.marching_steps)
    scene_ids = [item.strip() for item in args.scene_ids.split(",") if item.strip()]
    rows = []
    plot_payload = []

    for row_idx, scene_id in enumerate(scene_ids):
        input_path = Path(args.data_root) / "input_voxel_128" / f"{scene_id}.npy"
        gt_path = Path(args.data_root) / "gt_voxel_512" / f"{scene_id}.npy"
        input_full = np.load(input_path)[:, :3].astype(np.float64)
        gt_full = np.load(gt_path)[:, :3].astype(np.float64)
        input_subset = sample_points(input_full, args.subset_points, args.seed + row_idx)

        output_points, pred_only = run_one_pass(model, input_subset, device, args, args.seed + row_idx)
        np.savetxt(pred_dir / f"{scene_id}_subset{len(input_subset)}_onepass.xyz", output_points, fmt="%.8f")

        rows.append(
            {
                "scene_id": scene_id,
                "input_full_points": len(input_full),
                "gt_full_points": len(gt_full),
                "input_subset_points": len(input_subset),
                "pred_new_points": len(pred_only),
                "pred_total_points": len(output_points),
                "input_bbox_min": " ".join(f"{v:.6f}" for v in input_full.min(axis=0)),
                "input_bbox_max": " ".join(f"{v:.6f}" for v in input_full.max(axis=0)),
                "pred_bbox_min": " ".join(f"{v:.6f}" for v in output_points.min(axis=0)),
                "pred_bbox_max": " ".join(f"{v:.6f}" for v in output_points.max(axis=0)),
                "gt_bbox_min": " ".join(f"{v:.6f}" for v in gt_full.min(axis=0)),
                "gt_bbox_max": " ".join(f"{v:.6f}" for v in gt_full.max(axis=0)),
            }
        )
        plot_payload.append(
            (
                scene_id,
                sample_points(input_full, min(len(input_full), 30000), args.seed + 100 + row_idx),
                sample_points(output_points, min(len(output_points), 50000), args.seed + 200 + row_idx),
                sample_points(gt_full, min(len(gt_full), args.plot_gt_points), args.seed + 300 + row_idx),
                np.concatenate([input_full, gt_full], axis=0),
            )
        )

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(13.5, 7.8), dpi=180)
    titles = ["Input 128", "Model Output", "GT 512"]
    colors = ["#2b7bba", "#d15c2f", "#303030"]
    for r_idx, (scene_id, input_plot, pred_plot, gt_plot, all_ref) in enumerate(plot_payload):
        for c_idx, (points, title, color) in enumerate(
            [(input_plot, titles[0], colors[0]), (pred_plot, titles[1], colors[1]), (gt_plot, titles[2], colors[2])]
        ):
            ax = fig.add_subplot(len(plot_payload), 3, r_idx * 3 + c_idx + 1, projection="3d")
            scatter(ax, points, color, 0.25 if len(points) > 20000 else 0.7)
            equal_axes(ax, all_ref)
            ax.set_title(f"{scene_id} - {title}", fontsize=10)
    fig.tight_layout(pad=0.7)
    fig_path = fig_dir / "val_100231_10101_input_pred_gt.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print(f"device={device}")
    print(f"figure={fig_path}")
    print(f"metrics={csv_path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
