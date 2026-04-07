# PointTv1v2v3

本仓库在 **Pointcept** 上组织 **Point Transformer v1 / v2 / v3**（ScanNet 语义分割等）的实验脚本、配置与说明。代码主体来自上游 [Pointcept](https://github.com/Pointcept/Pointcept)，本仓库在根目录增加 **数据布局、权重路径、一键脚本与部分运行结果**。

**PointTv1v2v3 区别（思路、网络结构、代码对照）**：[docs/POINT_TRANSFORMERS_V1_V2_V3.md](docs/POINT_TRANSFORMERS_V1_V2_V3.md)

### 可视化示例（PTv3 · ScanNet test 子集）

以下为 **PTv3** 在 **test_sub10**（约 1/10 test 场景）上的预测 **三维散点** 图（由 `scripts/make_sub10_vis_and_report.py` 生成；每图含两种视角）。颜色表示 **预测语义类别 id**（`tab20` 色带），详细类别与色值见同目录下的报告与图例。

<p align="center">
  <b>scene0707_00</b> · <b>scene0711_00</b><br/>
  <img src="runs/ptv3_test_sub10/vis/scene0707_00_pred_3d.png" alt="scene0707_00 3D" width="48%" />
  <img src="runs/ptv3_test_sub10/vis/scene0711_00_pred_3d.png" alt="scene0711_00 3D" width="48%" />
</p>
<p align="center">
  <b>scene0714_00</b> · <b>scene0715_00</b><br/>
  <img src="runs/ptv3_test_sub10/vis/scene0714_00_pred_3d.png" alt="scene0714_00 3D" width="48%" />
  <img src="runs/ptv3_test_sub10/vis/scene0715_00_pred_3d.png" alt="scene0715_00 3D" width="48%" />
</p>

**类别—颜色对照**：[`class_color_legend_tab20.png`](runs/ptv3_test_sub10/vis/class_color_legend_tab20.png) · **报告**：[`SUB10_REPORT.md`](runs/ptv3_test_sub10/SUB10_REPORT.md)

---

## Pointcept 是什么

**Pointcept** 是开源的 **3D 点云深度学习框架**：统一数据管线、增强，`tools/train.py` / `tools/test.py` 入口，并在同一套代码里注册多种 **backbone** 与数据集（ScanNet、S3DIS 等）。本仓库中的 **`Pointcept/`** 目录即该框架的源码树；训练与测试均需进入该目录并设置 `export PYTHONPATH=./`。

---

## PTv1、PTv2、PTv3 的区别（概览）

| | **PTv1** | **PTv2** | **PTv3** |
|---|----------|----------|----------|
| **论文** | Point Transformer（ICCV 2021） | Point Transformer V2（NeurIPS 2022） | Point Transformer V3（CVPR 2024 等） |
| **骨干配置名（示例）** | `PointTransformer-Seg50` | `PT-v2m2` / `PT-v2m1` 等 | `PT-v3m1` |
| **特点** | 早期点云 Transformer 分割设计 | GVA、分区池化；v2m2 为省显存常用配置 | 高效骨干，可选 FlashAttention；常配 **Hugging Face 权重** |
| **本仓库 ScanNet 配置示例** | `semseg-pt-v1-0-base.py` | `semseg-pt-v2m2-0-base.py` | `semseg-pt-v3m1-0-base.py` |
| **公开权重** | 官方 README 未集中提供现成 HF 仓（需自训或他处获取） | 同上 | **Hugging Face `Pointcept/PointTransformerV3`** 提供实验与 `model_best.pth` |

三者均在 **同一 Pointcept 代码库** 中实现，差异主要在 **模型结构（`backbone.type`）与对应配置文件**，数据管线（如 `ScanNetDataset`）可共用。

---

## 环境与依赖说明文件

详细 Conda / PyTorch / `pointops` 编译等说明见仓库根目录：

**[`requirements-pointcept-env.txt`](requirements-pointcept-env.txt)**

（该文件为 **环境约定说明**，不是纯 `pip install -r` 的锁定列表；完整安装步骤以 **`Pointcept/README.md`** 为准。）

---

## 数据集与权重在本项目中的位置

| 内容 | 路径 |
|------|------|
| **ScanNet 预处理数据根目录（本仓库）** | **`data/scannet_processed/`**（`train/`、`val/`、`test/` 下为 `*.pth` 或场景子目录） |
| **Pointcept 读取用的数据根** | **`Pointcept/data/scannet`** → 建议软链到上述目录：`ln -sfn <本仓库>/data/scannet_processed <本仓库>/Pointcept/data/scannet` |
| **PTv3 预训练权重（示例）** | **`models/ptv3/scannet-semseg-pt-v3m1-0-base/model/model_best.pth`**（需自行从 Hugging Face 下载） |
| **PTv1 / PTv2 权重** | 无默认 HF 仓；自训产物通常在 **`Pointcept/exp/.../model/`** 或你指定的 `save_path/model/` |

数据转换辅助脚本：**`scripts/convert_scannet_npy_to_pth.py`**、**`scripts/fix_scannet_pth_segment20.py`**（若 `segment20.npy` 未写入 `.pth`）。

---

## 核心启动方式说明

所有训练 / 测试均在 **`Pointcept/`** 下执行，并设置 **`export PYTHONPATH=./`**（或 `PYTHONPATH=<本仓库>/Pointcept`）。

- **训练**：`python tools/train.py --config-file <配置.py> --num-gpus N --options save_path=... [其它键=值]`
- **测试**：`python tools/test.py --config-file <配置.py> --num-gpus 1 --options save_path=... weight=... [data.test.split=...]`

**`--config-file`** 指向 **`Pointcept/configs/scannet/`** 下对应 PT 版本的语义分割配置；**`--options`** 用键值对 **覆盖** 配置中的字段（如 `save_path`、`weight`、`data.test.split`）。多卡时 **`--num-gpus`** 与总 **`batch_size`** 需可整除。

---

## PTv1 / PTv2 / PTv3 在本项目中的启动示例

以下假定已激活 **`pointcept`** 环境，且 **`Pointcept/data/scannet`** 已指向 **`data/scannet_processed`**。

### 训练（正式配置，耗时长）

```bash
cd Pointcept && export PYTHONPATH=./

# PTv1 · ScanNet
python tools/train.py --config-file configs/scannet/semseg-pt-v1-0-base.py --num-gpus 1 \
  --options save_path=../runs/ptv1_exp num_worker=8

# PTv2 · ScanNet（常用 v2m2）
python tools/train.py --config-file configs/scannet/semseg-pt-v2m2-0-base.py --num-gpus 1 \
  --options save_path=../runs/ptv2_exp num_worker=8

# PTv3 · ScanNet
python tools/train.py --config-file configs/scannet/semseg-pt-v3m1-0-base.py --num-gpus 1 \
  --options save_path=../runs/ptv3_exp num_worker=8
```

### 测试（需有效 `weight=`）

```bash
cd Pointcept && export PYTHONPATH=./

python tools/test.py --config-file configs/scannet/semseg-pt-v1-0-base.py --num-gpus 1 \
  --options save_path=../runs/ptv1_eval weight=/path/to/model_best.pth num_worker=4

python tools/test.py --config-file configs/scannet/semseg-pt-v2m2-0-base.py --num-gpus 1 \
  --options save_path=../runs/ptv2_eval weight=/path/to/model_best.pth num_worker=4

python tools/test.py --config-file configs/scannet/semseg-pt-v3m1-0-base.py --num-gpus 1 \
  --options save_path=../runs/ptv3_eval weight=../models/ptv3/scannet-semseg-pt-v3m1-0-base/model/model_best.pth num_worker=4
```

PTv3 也可使用 HF 下载目录中的 **`config.py`** 作为 `--config-file`（与 `model_best.pth` 同目录时常用）。

### 一键脚本（本仓库 `scripts/`）

| 脚本 | 作用 |
|------|------|
| **`scripts/run_ptv1_smoke_5iter.sh`** | PTv1：仅 **5 个优化步**（`max_train_iters`），用于冒烟验证 |
| **`scripts/run_ptv2_smoke_5iter.sh`** | PTv2：同上 |
| **`scripts/run_ptv3_smoke_5iter.sh`** | PTv3：同上（配置中 **关闭 Flash**、**减小 patch**，便于消费级显存） |
| **`scripts/run_sub10_pipeline.sh`** | PTv3：划分 `test_sub10` → `tools/test.py` → 可视化与报告（需本地 PTv3 权重） |
| **`scripts/run_ptv2_val_sub10_pipeline.sh`** | PTv2：val 子集测试与报告（需 PTv2 权重） |
| **`scripts/continue_ptv3_from_stage7.sh`** | 从 HF 下载数据与 PTv3 权重并测试（需 token 等，见脚本内注释） |

---

## 仅跑 5 个 iter 的验证（PTv1 / PTv2 / PTv3）

用于快速检查 **数据、显存、前向与反传**（非完整训练）。实现上通过配置中的 **`max_train_iters=5`**（见 **`Pointcept/configs/_base_/default_runtime.py`** 与 **`Pointcept/pointcept/engines/train.py`**）。

| 版本 | 配置文件 | 默认日志目录（`save_path`） |
|------|-----------|-----------------------------|
| **PTv1** | **`Pointcept/configs/scannet/semseg-pt-v1-0-smoke.py`** | **`runs/ptv1_smoke_train/`** |
| **PTv2** | **`Pointcept/configs/scannet/semseg-pt-v2m2-0-smoke.py`** | **`runs/ptv2_smoke_train/`** |
| **PTv3** | **`Pointcept/configs/scannet/semseg-pt-v3m1-0-smoke.py`** | **`runs/ptv3_smoke_train/`** |

每个目录下通常包含：

- **`train.log`**：训练主日志  
- **`console.log`**（若用脚本 `tee`）：终端完整输出  
- **`config.py`**：当次运行配置快照  

**说明**：冒烟训练产生的 **`model/model_last.pth`** 体积常 **大于 GitHub 建议的 50MB**，默认 **不提交**（见根目录 **`.gitignore`** 与各 `runs/ptv*_smoke_train/model/README.txt`）；需要时在本地重新运行对应 `run_ptv*_smoke_5iter.sh` 生成。

说明文档示例：**`runs/ptv2_smoke_train/PTV2_SMOKE_REPORT.md`**（若存在）。

---

## Point Transformer v1 / v2 / v3 在本仓库中的位置

三者均由 Pointcept **内置实现**，通过 **配置文件** 选择不同 `backbone.type`，并非三个互不相关的独立项目。

| 版本 | 实现代码（`Pointcept/pointcept/models/`） | ScanNet 语义分割配置示例（`Pointcept/configs/scannet/`） | 配置中的典型骨干名 |
|------|-------------------------------------------|--------------------------------------------------------|----------------------|
| **PT v1** | `point_transformer/`（如 `point_transformer_seg.py`） | `semseg-pt-v1-0-base.py` | `PointTransformer-Seg50` |
| **PT v2** | `point_transformer_v2/`（如 `point_transformer_v2m1_origin.py`、`point_transformer_v2m2_base.py`） | `semseg-pt-v2m2-0-base.py`、`semseg-pt-v2m1-0-origin.py` 等 | `PT-v2m1`、`PT-v2m2` 等 |
| **PT v3** | `point_transformer_v3/`（如 `point_transformer_v3m1_base.py`） | `semseg-pt-v3m1-0-base.py` | `PT-v3m1` |

**说明**：配置里另有 **`PPT-v1m1`**（Point Prompt Training 等，如 `semseg-ppt-v1m1-0-sc-st-spunet.py`），名字含 “v1”，但与上表中的 **Point Transformer v1（`semseg-pt-v1-*`）** 不是同一系列，选用时请看配置文件名与 `backbone.type`。

**运行方式（与 Pointcept 官方一致）**：在 `Pointcept/` 下执行，例如测试 PTv3：

```bash
cd Pointcept && export PYTHONPATH=./
python tools/test.py --config-file configs/scannet/semseg-pt-v3m1-0-base.py --num-gpus 1 --options save_path=... weight=... 
```

PTv1 / PTv2 仅需将 `--config-file` 换成上表中对应配置文件路径，并准备相应权重与数据。

---

## 目录说明（与当前仓库对齐）

| 路径 | 作用 |
|------|------|
| **`Pointcept/`** | Pointcept 框架源码：`configs/`（含 **PTv1 / PTv2 / PTv3** 等配置）、`tools/`（train/test）、`pointcept/models/`（含 `point_transformer*`、`point_transformer_v2`、`point_transformer_v3`）、`libs/`（pointops 等）。训练/测试时进入此目录并设置 `PYTHONPATH=./`。详见上文「Point Transformer v1 / v2 / v3 在本仓库中的位置」。 |
| **`scripts/`** | 本仓库维护的辅助脚本：子集划分、可视化报告、资产迁移、PTv2 全流程检测等（见下表）。 |
| **`data/`** | **本地 ScanNet 等预处理数据根目录**（如 `scannet_processed/`）。**默认不提交到 Git**（体积大）。首次可用 `relocate_assets.sh` 从 `~/datasets` 迁入。 |
| **`models/`** | **预训练权重**（如 Hugging Face 下载的 `ptv3/`）。**默认不提交**（单文件常超 GitHub 100MB 限制）。 |
| **`runs/`** | 推理与实验输出：各次 `save_path` 下的 `config.py`、`result/`、`vis/`、报告等。例如 **`ptv2_val_sub10/`** 为 PTv2 val 子集全流程输出（日志、预测、图、报告）；**已纳入版本库的部分**以仓库内实际文件为准。 |
| **`logs/`** | 可选：其它后台测试等日志目录。 |
| **`LAYOUT.txt`** | 中文布局说明（与 `README` 互补）。 |
| **`docs/POINT_TRANSFORMERS_V1_V2_V3.md`** | **PointTv1v2v3 区别**：PTv1 / PTv2 / PTv3 思路、网络结构与实现代码对照（详细技术文档）。 |
| **`relocate_assets.sh`** | 将 `~/datasets/scannet_processed`、`~/models/ptv3`、整个 `~/runs` 合并进本仓库对应目录，并链接 `Pointcept/data/scannet` → 本仓库 `data/scannet_processed`。 |
| **`POINTCEPT_GIT_NOTE.txt`** | 说明本仓库如何将原独立 `Pointcept/.git` 备份，便于与上游同步或恢复。 |
| **`import_check.txt`** | 简单环境/路径检查占位（若有）。 |
| **`requirements-pointcept-env.txt`** | Conda / PyTorch / `pointops` 等环境说明（非 pip 锁定文件）。 |

### `scripts/` 脚本一览

| 脚本 | 说明 |
|------|------|
| `run_sub10_pipeline.sh` | 1/10 ScanNet test 子集：划分 → `tools/test.py` → 可视化与 `SUB10_REPORT.md`。 |
| `run_ptv2_val_sub10_pipeline.sh` | **PTv2**：val 约 1/10（最多 10 场景）→ 测试 → 3D 可视化；结果统一在 `runs/ptv2_val_sub10/`。 |
| `make_test_sub10_split.py` | 从 `test/` 中选约 1/10 场景，生成 `test_sub10` 软链。 |
| `make_val_sub10_split.py` | 从 `val/` 中选子集（`min(⌊val⌋/10, 10)` 个场景），生成 `val_sub10` 软链。 |
| `make_sub10_vis_and_report.py` | 读取子集预测与点云，生成 3D 可视化 PNG 与报告；可用参数切换 `test_sub10` / `val_sub10` 与输出目录。 |
| `sync_sub10_vis_from_home.sh` | 将 `~/runs/ptv3_test_sub10/vis` 同步到本仓库 `runs/`。 |
| `relocate_assets.sh`（根目录） | 资产迁入（见上）。 |
| `ptv2_pointcept_full_pipeline.sh` | PTv2：检查 Pointcept 配置、数据链、权重搜索、可选测试与 legacy 回退流程。 |
| `run_ptv1_smoke_5iter.sh` | PTv1：5 iter 冒烟训练（见上文「仅跑 5 个 iter」）。 |
| `run_ptv2_smoke_5iter.sh` | PTv2：5 iter 冒烟训练。 |
| `run_ptv3_smoke_5iter.sh` | PTv3：5 iter 冒烟训练（小 patch、无 Flash）。 |
| `continue_ptv3_from_stage7.sh` / `complete_ptv3.sh` 等 | PTv3 下载与测试流水线（见脚本内注释）。 |
| `convert_scannet_npy_to_pth.py` | 数据格式转换辅助。 |
| `fix_scannet_pth_segment20.py` | 从 `segment20.npy` 修正 `.pth` 中 `semantic_gt20`（若转换时未写入）。 |
| `check_import_path.py` | 导入路径检查。 |

---

## 环境约定（摘要）

- **Conda 环境名**：常用 **`pointcept`**；依赖与编译说明见 **[`requirements-pointcept-env.txt`](requirements-pointcept-env.txt)**。  
- **数据**：`Pointcept/data/scannet` → **`data/scannet_processed`**（`relocate_assets.sh` 可创建软链）。  
- **权重**：测试时在 **`--options`** 中指定 **`weight=`**（如 PTv3：`models/ptv3/.../model_best.pth`）。

---

## 克隆后快速准备

1. 克隆本仓库。  
2. 按 **[`requirements-pointcept-env.txt`](requirements-pointcept-env.txt)** 与 **`Pointcept/README.md`** 配置 Conda、PyTorch、**`libs/pointops`** 等。  
3. 准备 **ScanNet 预处理数据** 与 **权重**（自行下载或拷贝到 **`data/`**、**`models/`**）。  
4. 执行 **`bash relocate_assets.sh`**（若数据仍在 `~/datasets`、`~/models`、`~/runs`）。  
5. 激活 conda，进入 **`Pointcept/`**，设置 **`export PYTHONPATH=./`**，再运行 **`tools/train.py`** / **`tools/test.py`**（或上文一键脚本）。

---

## Git 与 GitHub 说明

- **不跟踪**：`/data/`、`/models/`、`*.log`（见根目录 `.gitignore`），避免超大文件与密钥进入仓库。  
- **权重与全量数据**：请使用 [Hugging Face](https://huggingface.co/) 或网盘等单独分发。  
- 推送前请在本机执行：  
  `git push -u origin main`  
  （HTTPS 需 Personal Access Token；或改用 SSH。）

---

## 上游与引用

- Pointcept：<https://github.com/Pointcept/Pointcept>  
- 若需恢复本仓库内 Pointcept 独立 git 历史，见 **`POINTCEPT_GIT_NOTE.txt`**。

---

## 论文与相关链接

与本仓库中 **Point Transformer v1 / v2 / v3** 及框架直接相关的论文（与 [Pointcept README](https://github.com/Pointcept/Pointcept) 一致）：

| 工作 | 说明 | 链接 |
|------|------|------|
| **Point Transformer V3** | *Simpler, Faster, Stronger*（PTv3） | [arXiv:2312.10035](https://arxiv.org/abs/2312.10035) · [项目](https://github.com/Pointcept/PointTransformerV3) · [Bib](https://xywu.me/research/ptv3/bib.txt) |
| **Point Transformer V2** | *Grouped Vector Attention and Partition-based Pooling*（NeurIPS 2022） | [arXiv:2210.05666](https://arxiv.org/abs/2210.05666) · [Bib](https://xywu.me/research/ptv2/bib.txt) |
| **Point Transformer** | 原版 PT（ICCV 2021 Oral）（常称 PTv1） | [arXiv:2012.09164](https://arxiv.org/abs/2012.09164) · [Bib](https://hszhao.github.io/papers/iccv21_pointtransformer_bib.txt) |
| **Pointcept** | 点云感知代码库说明（引用仓库） | [GitHub](https://github.com/Pointcept/Pointcept) |

数据集与评测常用：**[ScanNet](http://www.scan-net.org/)**。
