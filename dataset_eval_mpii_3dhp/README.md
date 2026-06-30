# MPI-INF-3DHP Evaluation

这个目录放 `MPI-INF-3DHP` 对比 `MediaPipe Holistic` 的脚本。

默认输出目录：

- `/home/lzq/mediapipe-src/output/mpi_inf_3dhp`

## 快速开始

先跑最短的 `TS5`：

```bash
/home/lzq/mediapipe-src/dataset_eval_mpii_3dhp/eval_mpii_3dhp_sequence.sh \
  /home/lzq/Downloads/mpi_inf_3dhp/mpi_inf_3dhp_test_set/mpi_inf_3dhp_test_set/TS5 \
  /home/lzq/.local/share/Trash/files/mediapipe-holistic-demo/.venv-tasks/bin/python \
  default
```

结果会写到：

- `/home/lzq/mediapipe-src/output/mpi_inf_3dhp/TS5`

## 调试长序列

例如只跑 `TS1` 的前 300 帧，每 5 帧取 1 帧：

```bash
/home/lzq/mediapipe-src/dataset_eval_mpii_3dhp/eval_mpii_3dhp_sequence.sh \
  /home/lzq/Downloads/mpi_inf_3dhp/mpi_inf_3dhp_test_set/mpi_inf_3dhp_test_set/TS1 \
  /home/lzq/.local/share/Trash/files/mediapipe-holistic-demo/.venv-tasks/bin/python \
  default \
  1 300 5
```

## 全部六段

```bash
/home/lzq/mediapipe-src/dataset_eval_mpii_3dhp/run_all_mpii_3dhp.sh \
  /home/lzq/Downloads/mpi_inf_3dhp/mpi_inf_3dhp_test_set/mpi_inf_3dhp_test_set \
  /home/lzq/.local/share/Trash/files/mediapipe-holistic-demo/.venv-tasks/bin/python
```

会额外生成：

- `/home/lzq/mediapipe-src/output/mpi_inf_3dhp/summary.csv`
- `/home/lzq/mediapipe-src/output/mpi_inf_3dhp/summary.md`

## 结果文件

每个序列目录下会生成：

- `gt.jsonl`
- `pred.jsonl`
- `eval_result.json`
- `analysis/frame_mpjpe_curve.png`
- `analysis/joint_error_curves.png`
- `analysis/3d_compare_frame_*.png`
- `analysis/overlay_2d_200/frame_*.jpg`
- `analysis/overlay_2d_200/overlay_summary.json`

## 只补 2D 连续对比图

如果 `TS1` 到 `TS6` 已经跑完，只想补每个序列连续 `200` 帧的 `2D skeleton comparison`：

```bash
/home/lzq/mediapipe-src/dataset_eval_mpii_3dhp/generate_2d_overlay_all.sh \
  /home/lzq/Downloads/mpi_inf_3dhp/mpi_inf_3dhp_test_set/mpi_inf_3dhp_test_set \
  /home/lzq/.local/share/Trash/files/mediapipe-holistic-demo/.venv-tasks/bin/python
```

默认从每个 `TS` 的第一个官方 `valid_frame` 开始，输出连续 `200` 张原始图像上的 `GT(绿) vs MediaPipe(红)` 叠加结果。
