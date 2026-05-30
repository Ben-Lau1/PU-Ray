# PU-Ray BuildingWorld 推理使用教程

这个仓库提供 BuildingWorld 点云上采样的推理版本，推荐入口是 `scripts/pu_ray_fast.py`。仓库内已包含默认推理 checkpoint：

```text
models/buildingworld_open3d_qcache_q256_gpu45.pt
```

## 1. 环境安装

```bash
conda create -n pu-ray python=3.8.17
conda activate pu-ray
pip install -r requirements.txt
pip install .
```

如果只运行 fast 推理脚本，还需要确保环境里有 `numpy`、`scipy`、`torch`。读取二进制 PLY 时会使用 `open3d`。

## 2. 单文件推理

`scripts/pu_ray_fast.py` 已经写入默认推理参数，最小命令只需要输入和输出路径：

```bash
python scripts/pu_ray_fast.py \
  --input path/to/input.ply \
  --output output/result.ply
```

支持输入格式：`.ply`、`.xyz`、`.txt`、`.csv`、`.npy`。输出格式默认是 `.ply`。

## 3. 默认推理参数

默认参数已经写在 `scripts/pu_ray_fast.py` 里：

| 参数 | 默认值 |
| --- | --- |
| `--model` | `models/buildingworld_open3d_qcache_q256_gpu45.pt` |
| `--output-root` | `output/128to512_pu_ray_fast` |
| `--r` | `16` |
| `--patch-k` | `16` |
| `--query-k` | `10` |
| `--num-op` | `256` |
| `--marching-steps` | `6` |
| `--batch-size` | `8192` |
| `--query-chunk-size` | `262144` |
| `--knn-workers` | `8` |
| `--op-mode` | `generated` |
| `--output-format` | `ply` |

需要指定 GPU 时：

```bash
python scripts/pu_ray_fast.py \
  --input path/to/input.ply \
  --output output/result.ply \
  --gpu 0
```

如果显存不足，优先降低：

```bash
--batch-size 4096
```

## 4. 批量推理

批量模式会扫描 `--input-root` 下的 `*_input*.ply` 文件，并把任务分配到 `--gpus` 指定的 GPU 上：

```bash
python scripts/pu_ray_fast.py \
  --input-root data/128to512/input \
  --output-root output/128to512_pu_ray_fast \
  --gpus 0,1,2,3 \
  --skip-existing
```

也可以直接使用脚本：

```bash
bash scripts/run_128to512_fast_multi_gpu.sh
```

常用覆盖方式：

```bash
INPUT_ROOT=/mnt/datasets/128to512/infer_building_test_xyz_dgcnn_step0097000 \
OUTPUT_ROOT=output/128to512_pu_ray_fast \
GPUS=0,1,2,3 \
bash scripts/run_128to512_fast_multi_gpu.sh
```

## 5. 输出文件

推理结果默认写到：

```text
output/128to512_pu_ray_fast/
```

批量推理日志和每个 GPU 的指标会写到：

```text
output/128to512_pu_ray_fast/_logs/
```

`metrics_gpu*.jsonl` 里包含每个样本的耗时、输入点数、生成点数和输出点数。

## 6. 常见问题

**找不到 checkpoint**：确认仓库中存在 `models/buildingworld_open3d_qcache_q256_gpu45.pt`。如果是从 GitHub 新 clone 的仓库，需要先安装 Git LFS 并执行 `git lfs pull`。

**CUDA out of memory**：降低 `--batch-size`，必要时降低 `--query-chunk-size`。

**批量模式没有找到输入**：默认批量扫描 `*_input*.ply`。如果文件命名不同，可以用单文件模式逐个推理，或者先把输入文件改成该命名格式。
