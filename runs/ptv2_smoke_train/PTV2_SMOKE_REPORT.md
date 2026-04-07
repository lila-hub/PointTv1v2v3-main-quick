# PTv2 ScanNet 短跑（5 iter）记录

## 结论

- **训练可正常启动**：`max_train_iters=5` 后按预期退出；前向、反传、优化器与保存 `model_last.pth` 均执行成功。
- **指标（最近一次成功跑，标签已修正）**：5 个 iter 的 **batch loss** 约在 **3.0～3.3**（随机初始化 + 20 类交叉熵，属合理范围）；**epoch 平均 loss ≈ 3.144**（见 `train.log` / TensorBoard `train/loss`）。
- **数据说明**：若 `.pth` 中 `semantic_gt20` 全为 `-1`（转换脚本未读到 `segment20.npy`），会出现 **loss: nan**。已在本仓库用 `scripts/fix_scannet_pth_segment20.py` 从各场景子目录的 `segment20.npy` 写回标签；并已在 `convert_scannet_npy_to_pth.py` 中增加对 `segment20.npy` 的支持，避免以后再生成错误标签。

## 日志与可视化

| 文件 | 说明 |
|------|------|
| `console_fixed.log` | 完整终端输出（含 5 次 iter 的 loss / lr） |
| `train.log` | Pointcept 训练日志 |
| `events.out.tfevents.*` | TensorBoard 事件（`train_batch/loss` 可能含历史 NaN 步；以最后一次成功 run 的 `train/loss` 为准） |

查看 TensorBoard：

```bash
conda activate pointcept
tensorboard --logdir /home/triplef/pointv3/runs/ptv2_smoke_train --port 6006
```

## 怎样下载数据集（本机布局）

1. 在 Hugging Face 上访问数据集 **`Pointcept/scannet-compressed`**，**同意 ScanNet 相关条款**，并配置 `HUGGINGFACE_HUB_TOKEN`（若需要）。
2. 下载并解压到例如 `~/pointv3/data/scannet_processed`（得到 `scannet.tar.gz` 及 `train/`、`val/`、`test/` 等）。
3. 若场景以 `coord.npy` 子目录形式存在，运行：

   ```bash
   python ~/pointv3/scripts/convert_scannet_npy_to_pth.py ~/pointv3/data/scannet_processed
   ```

4. 若已存在 `.pth` 但标签全为 `-1`，且同目录下有 `sceneXXXX/segment20.npy`，运行：

   ```bash
   python ~/pointv3/scripts/fix_scannet_pth_segment20.py ~/pointv3/data/scannet_processed
   ```

5. 链接 Pointcept 数据根：

   ```bash
   ln -sfn ~/pointv3/data/scannet_processed ~/pointv3/Pointcept/data/scannet
   ```

## 怎样启动训练

### 正式 PTv2（ScanNet，`semseg-pt-v2m2-0-base`）

```bash
cd ~/pointv3/Pointcept && export PYTHONPATH=./
python tools/train.py \
  --config-file configs/scannet/semseg-pt-v2m2-0-base.py \
  --num-gpus 1 \
  --options save_path=~/pointv3/exp/ptv2_scannet num_worker=8
```

（多卡时把 `--num-gpus` 改为 GPU 数，并按显存调整 `batch_size`。）

### 仅验证环境与 5 个 iter（本报告所用）

```bash
bash ~/pointv3/scripts/run_ptv2_smoke_5iter.sh
```

配置要点（`configs/scannet/semseg-pt-v2m2-0-smoke.py`）：

- `max_train_iters = 5`：在 `Pointcept/pointcept/engines/train.py` 的 `DefaultTrainer.train()` 中实现，达到步数后结束当前 epoch 并停止。
- `evaluate = False`：跳过验证集评测。
- 未包含 `PreciseEvaluator`：避免训后在全量 test 上长时间推理。

## 配置与代码改动摘要

- `configs/_base_/default_runtime.py`：新增可选字段 `max_train_iters`（默认 `None`）。
- `pointcept/engines/train.py`：`DefaultTrainer.train()` 在累计步数达到 `max_train_iters` 时提前结束训练。
