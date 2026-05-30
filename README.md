# PU-Ray — BuildingWorld Point Cloud Upsampling

PU-Ray upsamples sparse LiDAR point clouds via ray marching on an implicit surface.  
This repository contains the inference pipeline fine-tuned on the **BuildingWorld** dataset (128 → 512 points, 4× upsampling).

---

## 1. Environment Setup

```bash
conda create -n pu-ray python=3.8.17
conda activate pu-ray
pip install -r requirements.txt
pip install .
```

Verify:

```bash
pip show pu-ray
```

---

## 2. Checkpoint

The pre-trained checkpoint is included in `models/`:

```
models/buildingworld_open3d_qcache_q256_gpu45_last_model.pt
```

This is the final checkpoint trained on BuildingWorld Calgary scenes (120 epochs).

---

## 3. Inference

### Minimal command (all defaults apply)

```bash
pu_ray --input your_pointcloud.ply
```

Output is saved to `./output/output/<filename>.xyz`.

### Full options with defaults shown

```bash
pu_ray \
  --input          your_pointcloud.ply \
  --output-dir     output \
  --model          buildingworld_open3d_qcache_q256_gpu45_last_model \
  --r              4 \
  --patch-k        16 \
  --query-k        16 \
  --num-op         128 \
  --marching-steps 3 \
  --batch-size     2048
```

### Supported input formats

| Extension | Description |
|-----------|-------------|
| `.ply`    | PLY point cloud (recommended) |
| `.xyz`    | Space-separated XYZ text |
| `.csv`    | Comma-separated XYZ text |
| `.npy`    | NumPy array, first 3 columns used as XYZ |

### Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--r` | `4` | Upsampling rate (4 = 4×) |
| `--model` | `buildingworld_open3d_qcache_q256_gpu45_last_model` | Checkpoint name (stem of file in `models/`) |
| `--output-dir` | `output` | Subdirectory under `./output/` |
| `--batch-size` | `2048` | Reduce if GPU OOM |
| `--gpu` | auto | GPU index, e.g. `--gpu 0` |
| `--fps` | off | Apply FPS to trim output to exactly `r×` input size |

### Example: upsample a single PLY file

```bash
pu_ray --input scene_128pts.ply --output-dir my_result --fps
```

Result: `./output/my_result/scene_128pts.xyz`

### Example: specify GPU

```bash
pu_ray --input scene_128pts.ply --gpu 0
```

---

## 4. Output

The output is a plain-text XYZ file (space-separated, 6 decimal places):

```
x1 y1 z1
x2 y2 z2
...
```

You can open it directly in CloudCompare or MeshLab.

---

## 5. Troubleshooting

**CUDA out of memory** — reduce `--batch-size`, e.g. `--batch-size 512`.

**Input too large** — the pipeline automatically applies FPS to reduce inputs above 50 000 points before upsampling.

**Wrong point count in output** — add `--fps` to enforce exact `r×` output size via farthest-point sampling.
