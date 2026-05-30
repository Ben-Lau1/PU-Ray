#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "models" / "buildingworld_open3d_qcache_q256_gpu45.pt"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "128to512_pu_ray_fast"


def add_repo_to_path():
    repo = REPO_ROOT
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def query_tree(tree, points, k, workers):
    try:
        return tree.query(points, k=k, workers=workers)
    except TypeError:
        return tree.query(points, k=k)


def load_model(model_path, device, marching_steps):
    add_repo_to_path()
    from pu_ray.models import PUray

    model = PUray(device=device, steps=marching_steps).to(device)
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    clean = OrderedDict()
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        clean[key] = value
    model.load_state_dict(clean)
    model.eval()
    return model.double().to(device)


def read_ascii_ply(path):
    vertex_count = None
    properties = []
    with open(path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            stripped = line.strip()
            if stripped.startswith("format ") and "ascii" not in stripped:
                raise ValueError(f"Only ascii PLY is supported by fast reader: {path}")
            if stripped.startswith("element vertex"):
                vertex_count = int(stripped.split()[-1])
            elif stripped.startswith("property ") and vertex_count is not None:
                parts = stripped.split()
                if len(parts) >= 3:
                    properties.append(parts[-1])
            elif stripped == "end_header":
                break

        if vertex_count is None:
            raise ValueError(f"No vertex count in PLY header: {path}")
        data = np.loadtxt(f, dtype=np.float64, max_rows=vertex_count)

    if data.ndim == 1:
        data = data.reshape(1, -1)
    if {"x", "y", "z"}.issubset(properties):
        cols = [properties.index("x"), properties.index("y"), properties.index("z")]
        return np.asarray(data[:, cols], dtype=np.float64)
    return np.asarray(data[:, :3], dtype=np.float64)


def load_points(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)[:, :3].astype(np.float64, copy=False)
    if suffix == ".ply":
        try:
            return read_ascii_ply(path)
        except ValueError:
            import open3d as o3d

            pcd = o3d.io.read_point_cloud(str(path))
            return np.asarray(pcd.points, dtype=np.float64)
    if suffix == ".xyz" or suffix == ".txt":
        return np.loadtxt(path, dtype=np.float64)[:, :3]
    if suffix == ".csv":
        return np.loadtxt(path, dtype=np.float64, delimiter=",")[:, :3]
    raise ValueError(f"Unsupported point cloud format: {path}")


def write_xyz(path, points):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, points, fmt="%.6f")


def write_ply(path, points):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        np.savetxt(f, points, fmt="%.6f")


def write_points(path, points, output_format):
    if output_format == "npy":
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, points.astype(np.float32, copy=False))
    elif output_format == "ply":
        write_ply(path, points)
    else:
        write_xyz(path, points)


def make_query_points(points, r, query_k, workers):
    n_points = len(points)
    per_point = max(0, int(r) - 1)
    if n_points < 2 or per_point == 0:
        return np.empty((0, 3), dtype=np.float64)

    k_search = min(max(query_k, per_point) + 1, n_points)
    tree = cKDTree(points)
    _, indices = query_tree(tree, points, k_search, workers)
    indices = np.asarray(indices)
    if indices.ndim == 1:
        indices = indices.reshape(-1, 1)

    neighbour_indices = indices[:, 1:]
    if neighbour_indices.shape[1] == 0:
        return np.empty((0, 3), dtype=np.float64)
    if neighbour_indices.shape[1] < per_point:
        reps = int(np.ceil(per_point / neighbour_indices.shape[1]))
        neighbour_indices = np.tile(neighbour_indices, (1, reps))
    neighbour_indices = neighbour_indices[:, :per_point]

    neighbours = points[neighbour_indices]
    fractions = (np.arange(per_point, dtype=np.float64) + 1.0) / (per_point + 1.0)
    queries = points[:, None, :] + (neighbours - points[:, None, :]) * fractions[None, :, None]
    return np.ascontiguousarray(queries.reshape(-1, 3), dtype=np.float64)


def sample_op_bases(points, num_op, seed, mode):
    n_points = len(points)
    if num_op <= 0 or num_op >= n_points:
        return points.copy()
    rng = np.random.default_rng(seed)
    if mode == "stride":
        order = np.argsort(points[:, 0] + points[:, 1] * 1e-3 + points[:, 2] * 1e-6)
        take = np.linspace(0, n_points - 1, num_op, dtype=np.int64)
        return points[order[take]].copy()
    indices = rng.choice(n_points, size=num_op, replace=False)
    return points[indices].copy()


def make_op_points(points, input_tree, patch_k, num_op, seed, mode, workers):
    bases = sample_op_bases(points, num_op, seed, mode)
    if mode == "input":
        return bases

    k = min(max(1, patch_k), len(points))
    _, indices = query_tree(input_tree, bases, k, workers)
    indices = np.asarray(indices)
    if indices.ndim == 1:
        indices = indices.reshape(-1, 1)

    neighbours = points[indices]
    rel = neighbours - bases[:, None, :]
    cov = np.einsum("nki,nkj->nij", rel, rel, optimize=True) / float(k)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(len(bases), 1))
    return bases + signs * np.sqrt(eigvals)


def run_model_for_queries(
    model,
    device,
    points,
    queries,
    input_tree,
    op_tree,
    op_points,
    patch_k,
    batch_size,
    query_chunk_size,
    workers,
):
    if len(queries) == 0:
        return np.empty((0, 3), dtype=np.float64), {"knn_seconds": 0.0, "forward_seconds": 0.0}

    outputs = []
    knn_seconds = 0.0
    forward_seconds = 0.0
    k = min(max(1, patch_k), len(points))

    with torch.inference_mode():
        for start in range(0, len(queries), query_chunk_size):
            end = min(start + query_chunk_size, len(queries))
            q_chunk = np.ascontiguousarray(queries[start:end], dtype=np.float64)

            t0 = time.perf_counter()
            _, knn_indices = query_tree(input_tree, q_chunk, k, workers)
            _, op_indices = query_tree(op_tree, q_chunk, 1, workers)
            knn_seconds += time.perf_counter() - t0

            knn_indices = np.asarray(knn_indices)
            if knn_indices.ndim == 1:
                knn_indices = knn_indices.reshape(-1, 1)
            op_indices = np.asarray(op_indices).reshape(-1)

            op_pos_np = np.ascontiguousarray(op_points[op_indices], dtype=np.float64)
            knn_np = np.ascontiguousarray(points[knn_indices], dtype=np.float64)
            knn_rel = knn_np - op_pos_np[:, None, :]
            query_rel = q_chunk - op_pos_np

            knn_depths = np.linalg.norm(knn_rel, axis=-1, keepdims=True)
            scaling = np.maximum(knn_depths.max(axis=1, keepdims=True), 1e-12)
            knn_norm = knn_rel / scaling

            query_depths = np.linalg.norm(query_rel, axis=1, keepdims=True)
            query_vectors = query_rel / np.maximum(query_depths, 1e-12)

            for b_start in range(0, len(q_chunk), batch_size):
                b_end = min(b_start + batch_size, len(q_chunk))
                query_t = torch.from_numpy(query_vectors[b_start:b_end]).to(device=device, dtype=torch.double)
                knn_t = torch.from_numpy(knn_norm[b_start:b_end]).to(device=device, dtype=torch.double)
                scaling_t = torch.from_numpy(scaling[b_start:b_end]).to(device=device, dtype=torch.double)
                op_t = torch.from_numpy(op_pos_np[b_start:b_end]).to(device=device, dtype=torch.double)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                _, _, _, _, cumulative_depth, epsilon = model(knn_t, query_t)
                out_t = query_t * (cumulative_depth + epsilon)
                out_t = out_t * scaling_t.squeeze(1)
                out_t = out_t + op_t
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                forward_seconds += time.perf_counter() - t1
                outputs.append(out_t.detach().cpu().numpy())

    return np.concatenate(outputs, axis=0), {
        "knn_seconds": knn_seconds,
        "forward_seconds": forward_seconds,
    }


def infer_points(model, device, points, args, case_seed):
    points = np.ascontiguousarray(points[:, :3], dtype=np.float64)
    input_tree = cKDTree(points)

    t_query = time.perf_counter()
    queries = make_query_points(points, args.r, args.query_k, args.knn_workers)
    query_seconds = time.perf_counter() - t_query

    t_op = time.perf_counter()
    op_points = make_op_points(
        points,
        input_tree,
        args.patch_k,
        args.num_op,
        case_seed,
        args.op_mode,
        args.knn_workers,
    )
    op_tree = cKDTree(op_points)
    op_seconds = time.perf_counter() - t_op

    pred, timings = run_model_for_queries(
        model=model,
        device=device,
        points=points,
        queries=queries,
        input_tree=input_tree,
        op_tree=op_tree,
        op_points=op_points,
        patch_k=args.patch_k,
        batch_size=args.batch_size,
        query_chunk_size=args.query_chunk_size,
        workers=args.knn_workers,
    )
    output = np.concatenate([points, pred], axis=0)
    timings.update(
        {
            "query_seconds": query_seconds,
            "op_seconds": op_seconds,
            "input_points": int(len(points)),
            "query_points": int(len(queries)),
            "pred_points": int(len(pred)),
            "output_points": int(len(output)),
        }
    )
    return output, timings


def infer_file(model, device, input_path, output_path, args, case_seed):
    total_start = time.perf_counter()
    points = load_points(input_path)
    output, timings = infer_points(model, device, points, args, case_seed)
    write_points(output_path, output, args.output_format)
    total_seconds = time.perf_counter() - total_start
    metrics = dict(timings)
    metrics.update(
        {
            "input": str(input_path),
            "output": str(output_path),
            "total_seconds": total_seconds,
            "r": int(args.r),
            "patch_k": int(args.patch_k),
            "query_k": int(args.query_k),
            "num_op": int(args.num_op),
            "op_mode": args.op_mode,
        }
    )
    return metrics


def case_id_from_input(path):
    path = Path(path)
    parent = path.parent.name
    stem = path.stem
    for suffix in ["_input_raw", "_input", "_input_normalized"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    if parent.isdigit():
        return parent
    return stem


def output_path_for(input_path, input_root, output_root, output_format, preserve_tree):
    input_path = Path(input_path)
    ext = ".npy" if output_format == "npy" else f".{output_format}"
    case_id = case_id_from_input(input_path)
    if preserve_tree and input_root:
        rel_parent = input_path.parent.relative_to(input_root)
        return Path(output_root) / rel_parent / f"{case_id}{ext}"
    return Path(output_root) / f"{case_id}{ext}"


def scan_inputs(input_root):
    input_root = Path(input_root)
    grouped = {}
    for path in input_root.rglob("*_input*.ply"):
        name = path.name
        if "normalized" in name:
            continue
        case_id = case_id_from_input(path)
        current = grouped.get(case_id)
        if current is None:
            grouped[case_id] = path
        elif path.name.endswith("_input_raw.ply"):
            grouped[case_id] = path
    return [grouped[key] for key in sorted(grouped, key=lambda x: int(x) if x.isdigit() else x)]


def estimate_ply_vertices(path):
    path = Path(path)
    if path.suffix.lower() != ".ply":
        return 0
    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("element vertex"):
                return int(stripped.split()[-1])
            if stripped == "end_header":
                break
    return 0


def write_task_lists(tasks, output_root, gpus):
    output_root = Path(output_root)
    log_dir = output_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    loads = {gpu: 0 for gpu in gpus}
    assigned = {gpu: [] for gpu in gpus}
    for input_path, output_path, point_count in sorted(tasks, key=lambda item: item[2], reverse=True):
        gpu = min(gpus, key=lambda item: loads[item])
        assigned[gpu].append((input_path, output_path))
        loads[gpu] += max(1, point_count)

    list_paths = {}
    for gpu, items in assigned.items():
        list_path = log_dir / f"tasks_gpu{gpu}.tsv"
        with open(list_path, "w") as f:
            for input_path, output_path in items:
                f.write(f"{input_path}\t{output_path}\n")
        list_paths[gpu] = list_path
    return list_paths, loads


def run_parent(args):
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    inputs = scan_inputs(input_root)
    if args.limit:
        inputs = inputs[: args.limit]
    tasks = []
    for input_path in inputs:
        output_path = output_path_for(
            input_path,
            input_root,
            output_root,
            args.output_format,
            args.preserve_tree,
        )
        if args.skip_existing and output_path.exists():
            continue
        tasks.append((input_path, output_path, estimate_ply_vertices(input_path)))

    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    list_paths, loads = write_task_lists(tasks, output_root, gpus)
    manifest = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "total_tasks": len(tasks),
        "gpus": gpus,
        "point_loads": loads,
        "args": vars(args),
    }
    with open(output_root / "_logs" / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    procs = []
    for gpu, list_path in list_paths.items():
        if list_path.stat().st_size == 0:
            continue
        log_path = output_root / "_logs" / f"gpu{gpu}.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--input-list",
            str(list_path),
            "--output-root",
            str(output_root),
            "--model",
            args.model,
            "--gpu",
            str(gpu),
            "--r",
            str(args.r),
            "--patch-k",
            str(args.patch_k),
            "--query-k",
            str(args.query_k),
            "--num-op",
            str(args.num_op),
            "--marching-steps",
            str(args.marching_steps),
            "--batch-size",
            str(args.batch_size),
            "--query-chunk-size",
            str(args.query_chunk_size),
            "--knn-workers",
            str(args.knn_workers),
            "--op-mode",
            args.op_mode,
            "--output-format",
            args.output_format,
            "--seed",
            str(args.seed),
        ]
        if args.skip_existing:
            cmd.append("--skip-existing")
        log_f = open(log_path, "w")
        procs.append((gpu, subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT), log_f))
        print(f"START gpu={gpu} tasks={sum(1 for _ in open(list_path))} log={log_path}", flush=True)

    failed = False
    for gpu, proc, log_f in procs:
        ret = proc.wait()
        log_f.close()
        print(f"END gpu={gpu} ret={ret}", flush=True)
        if ret != 0:
            failed = True
    if failed:
        raise SystemExit(1)


def run_worker(args):
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)

    model = load_model(args.model, device, args.marching_steps)
    print(f"device={device}", flush=True)

    if args.input_list:
        with open(args.input_list, "r") as f:
            pairs = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    else:
        if not args.input or not args.output:
            raise ValueError("--input and --output are required for single-file mode")
        pairs = [[args.input, args.output]]

    metrics_path = Path(args.output_root) / "_logs" / f"metrics_gpu{args.gpu if args.gpu is not None else 'cpu'}.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "a") as metrics_f:
        for idx, (input_path, output_path) in enumerate(pairs):
            output_path = Path(output_path)
            if args.skip_existing and output_path.exists():
                print(f"SKIP existing {output_path}", flush=True)
                continue
            case_seed = args.seed + idx
            print(f"START {input_path}", flush=True)
            metrics = infer_file(model, device, input_path, output_path, args, case_seed)
            metrics_f.write(json.dumps(metrics) + "\n")
            metrics_f.flush()
            print(
                "DONE "
                f"{input_path} output_points={metrics['output_points']} "
                f"total={metrics['total_seconds']:.3f}s "
                f"query={metrics['query_seconds']:.3f}s "
                f"knn={metrics['knn_seconds']:.3f}s "
                f"forward={metrics['forward_seconds']:.3f}s "
                f"out={output_path}",
                flush=True,
            )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--input-root")
    parser.add_argument("--input-list")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--patch-k", type=int, default=16)
    parser.add_argument("--query-k", type=int, default=10)
    parser.add_argument("--num-op", type=int, default=256)
    parser.add_argument("--marching-steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--query-chunk-size", type=int, default=262144)
    parser.add_argument("--knn-workers", type=int, default=8)
    parser.add_argument("--op-mode", choices=["generated", "input", "random", "stride"], default="generated")
    parser.add_argument("--output-format", choices=["ply", "xyz", "npy"], default="ply")
    parser.add_argument("--preserve-tree", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.input_root and not args.input_list:
        run_parent(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
