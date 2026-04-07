# PTv3 ScanNet 测试子集（1/10）可视化报告

- 生成时间：2026-04-02T17:46:51
- 子集目录：`/home/triplef/pointv3/data/scannet_processed/test_sub10`（test 集约 1/10 场景）
- 推理输出：`/home/triplef/pointv3/runs/ptv3_test_sub10/result`
- 本报告：`/home/triplef/pointv3/runs/ptv3_test_sub10/SUB10_REPORT.md`
- 完整测试日志：`/home/triplef/pointv3/runs/ptv3_test_sub10/test_sub10.log`

## 推理摘要

| 项目 | 说明 |
|------|------|
| 场景数 | 10（在 `test` 共 100 个 `.pth` 中取约 1/10） |
| 日志汇总行 | `[2026-04-02 17:25:03,071 INFO test.py line 317 7009] Val result: mIoU/mAcc/allAcc 0.0000/0.0000/0.0000` |
| 指标解读 | ScanNet **官方 test** 无公开语义真值；转换数据里标签多为占位，**mIoU 等数值通常无意义**。下图为 **预测类别** 的 **三维散点**（双视角）。 |

## 颜色与类别（matplotlib `tab20`）

点颜色由 **预测类别 id（0–19）** 映射到 `tab20` 色带；**与 `make_sub10_vis_and_report.py` 中 `vmin=0, vmax=19` 的 `Normalize` 一致**。

![类别颜色对照](vis/class_color_legend_tab20.png)

| id | 类别 | 色值（hex，tab20） |
|----|------|---------------------|
| 0 | wall | `#1f77b4` |
| 1 | floor | `#aec7e8` |
| 2 | cabinet | `#ff7f0e` |
| 3 | bed | `#ffbb78` |
| 4 | chair | `#2ca02c` |
| 5 | sofa | `#98df8a` |
| 6 | table | `#d62728` |
| 7 | door | `#ff9896` |
| 8 | window | `#9467bd` |
| 9 | bookshelf | `#c5b0d5` |
| 10 | picture | `#8c564b` |
| 11 | counter | `#c49c94` |
| 12 | desk | `#e377c2` |
| 13 | curtain | `#f7b6d2` |
| 14 | refridgerator | `#7f7f7f` |
| 15 | shower curtain | `#c7c7c7` |
| 16 | toilet | `#bcbd22` |
| 17 | sink | `#dbdb8d` |
| 18 | bathtub | `#17becf` |
| 19 | otherfurniture | `#9edae5` |

## 可视化说明

各场景为 **matplotlib 三维散点**：左/右为两种视角（方位角与仰角不同），颜色为 **预测语义类别 id**（0–19）。点云超过 120000 点时 **随机下采样**（每场景固定种子），以兼顾速度与可读性。

### scene0707_00

![scene0707_00](vis/scene0707_00_pred_3d.png)

### scene0708_00

![scene0708_00](vis/scene0708_00_pred_3d.png)

### scene0709_00

![scene0709_00](vis/scene0709_00_pred_3d.png)

### scene0710_00

![scene0710_00](vis/scene0710_00_pred_3d.png)

### scene0711_00

![scene0711_00](vis/scene0711_00_pred_3d.png)

### scene0712_00

![scene0712_00](vis/scene0712_00_pred_3d.png)

### scene0713_00

![scene0713_00](vis/scene0713_00_pred_3d.png)

### scene0714_00

![scene0714_00](vis/scene0714_00_pred_3d.png)

### scene0715_00

![scene0715_00](vis/scene0715_00_pred_3d.png)

### scene0716_00

![scene0716_00](vis/scene0716_00_pred_3d.png)

## 复现命令摘要

```bash
conda activate pointcept
cd ~/pointv3 && python scripts/make_test_sub10_split.py
cd ~/pointv3/Pointcept && export PYTHONPATH=./
python tools/test.py --config-file ~/pointv3/models/ptv3/scannet-semseg-pt-v3m1-0-base/config.py \
  --num-gpus 1 --options save_path=~/pointv3/runs/ptv3_test_sub10 \
  weight=~/pointv3/models/ptv3/scannet-semseg-pt-v3m1-0-base/model/model_best.pth \
  data.test.split=test_sub10 num_worker=4
python ~/pointv3/scripts/make_sub10_vis_and_report.py
```
