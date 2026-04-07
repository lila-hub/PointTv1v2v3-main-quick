# Point Transformer v1 / v2 / v3：思路、结构与代码对照

本文说明在 **Pointcept** 框架内，**PTv1**、**PTv2**、**PTv3** 的设计脉络、网络形态差异，以及在本仓库 **`Pointcept/pointcept/models/`** 中的**实现文件与注册名**对应关系。三者共用同一套数据管线（如 `ScanNetDataset`）与训练入口（`tools/train.py`），差异主要在 **backbone 实现**与 **配置文件中的 `model.backbone.type`**。

---

## 1. 整体思路的演进

### 1.1 PTv1（Point Transformer，ICCV 2021）

- **核心思想**：在点云上做 **基于邻域的注意力**，用相对位置编码几何关系；配合 **FPS 下采样 + KNN 聚合** 构成 U-Net 式 **编码器—解码器** 分割网络。
- **表征**：以 **连续坐标 + 点特征** 为主，通过 `pointops` 在可变点数上算子聚合。
- **特点**：结构直观，但深层堆叠与邻域注意力在 **显存与速度** 上压力较大；Pointcept 中的实现与论文细节可能略有出入（见源码文件头注释）。

### 1.2 PTv2（NeurIPS 2022）

- **核心思想**：**分组向量注意力（Grouped Vector Attention, GVA）** 与 **基于网格的分区池化（Grid Pooling）**，在保持表达能力的同时控制计算与显存。
- **结构**：多尺度 **编码—解码**，下采样用 **GridPool**（体素网格聚合），上采样用 **UnpoolWithSkip**；注意力块为 **GroupedVectorAttention**，可对位置编码做 **乘性（PE multiplier）/加性（PE bias）** 等配置（**v2m2** 常关闭部分项以省显存）。
- **与 v1 对比**：不再沿用 v1 里同一套 `PointTransformerLayer` 公式，而是 **GVA + 规则网格池化** 的更系统化的层次设计。

### 1.3 PTv3（CVPR 2024 等）

- **核心思想**：在 **稀疏体素 / 序列化顺序** 上做大感受野注意力，引入 **Serialized Attention**、可选 **FlashAttention**、**空间填充曲线（z-order、Hilbert 等）** 上的高效计算，并常与 **SparseConv（spconv）** 结合做 patch 化特征组织。
- **结构**：使用 **`Point` 结构体** 传递 `coord`、`feat`、`offset`、`grid_coord` 等；**多阶段 stride**、**patch 内注意力**，支持 **RPE**、**PDNorm** 等模块。
- **与 v2 对比**：更强调 **工程上的可扩展性**（大场景、室内外），以及 **与稀疏卷积、FlashAttention 生态** 的对接；配置项更多（如 `enable_flash`、`enc_patch_size` / `dec_patch_size`）。

---

## 2. 网络结构要点对照

| 维度 | PTv1 | PTv2 | PTv3 |
|------|------|------|------|
| **典型注册名** | `PointTransformer-Seg50` 等 | `PT-v2m2`、`PT-v2m1` 等 | `PT-v3m1` 等 |
| **注意力形式** | 单层的 `PointTransformerLayer`（KNN 邻域 + 相对位置线性层 + softmax 权重） | **GroupedVectorAttention**（分组 + `weight_encoding`） | **SerializedAttention**（patch 内 QKV，可选 Flash、RPE） |
| **下采样 / 多尺度** | `TransitionDown`（FPS + KNN 分组池化等） | **GridPool**（`voxel_grid` + CSR 聚合） | **spconv** 下采样 + 网格坐标与 **stride** 配置 |
| **上采样** | `TransitionUp` + `pointops.interpolation` | **UnpoolWithSkip**（map / interp） | 解码器侧与 skip 融合（模块化为 `PointSequential` 等） |
| **归一化** | 多为 `BatchNorm1d` + `LayerNorm1d`（自定义） | **PointBatchNorm** | **PDNorm** 等（与 PPT 等扩展共用能力） |
| **分割头侧封装** | 常为 **`DefaultSegmentor`**（`default.py`） | **`DefaultSegmentor`** | 常用 **`DefaultSegmentorV2`**（带 `seg_head`、与 `Point` 配合） |

---

## 3. 本仓库中的代码路径与注册名

以下路径均相对于仓库根目录下的 **`Pointcept/pointcept/models/`**。

### 3.1 PTv1

| 项目 | 说明 |
|------|------|
| **实现目录** | **`point_transformer/`** |
| **语义分割主文件** | **`point_transformer_seg.py`**：`PointTransformerSeg`、`PointTransformerLayer`、`Bottleneck`、`TransitionDown`、`TransitionUp` |
| **注册名（示例）** | `@MODELS.register_module("PointTransformer-Seg50")`（同文件还有 `Seg26`、`Seg38`） |
| **ScanNet 配置** | `configs/scannet/semseg-pt-v1-0-base.py` 中 `backbone.type="PointTransformer-Seg50"` |
| **依赖算子** | 主要 **`pointops`**（`knn_query_and_group`、`farthest_point_sampling`、`interpolation` 等） |

### 3.2 PTv2

| 项目 | 说明 |
|------|------|
| **实现目录** | **`point_transformer_v2/`** |
| **常用文件（v2m2）** | **`point_transformer_v2m2_base.py`**：`GroupedVectorAttention`、`Block`、`BlockSequence`、`GridPool`、`UnpoolWithSkip`，以及完整 **`PT-v2m2`** 网络 |
| **其它变体** | `point_transformer_v2m1_origin.py`（更接近论文原始设定）、`point_transformer_v2m3_pdnorm.py`（PDNorm 等） |
| **注册名（示例）** | `@MODELS.register_module("PT-v2m2")` |
| **ScanNet 配置** | `semseg-pt-v2m2-0-base.py`：`backbone.type="PT-v2m2"`，含 `grid_sizes`、`enc_channels`、`dec_channels`、`pe_multiplier` 等 |
| **依赖** | **`pointops`**、`torch_geometric.nn.pool.voxel_grid`、`torch_scatter.segment_csr`、`timm.DropPath` 等 |

### 3.3 PTv3

| 项目 | 说明 |
|------|------|
| **实现目录** | **`point_transformer_v3/`** |
| **常用文件** | **`point_transformer_v3m1_base.py`**：`SerializedAttention`、`RPE`、`Block`、`Encoder`、`Decoder`、`PT-v3m1` |
| **注册名** | `@MODELS.register_module("PT-v3m1")` |
| **ScanNet 配置** | `semseg-pt-v3m1-0-base.py`：`backbone.type="PT-v3m1"`，含 `order`（序列化顺序）、`enc_patch_size` / `dec_patch_size`、`enable_flash`、`stride` 等 |
| **分割封装** | 配置中常为 **`DefaultSegmentorV2`**（`pointcept/models/default.py`），`forward` 使用 **`Point`** 结构 |
| **依赖** | **`spconv.pytorch`**、`torch_scatter`、可选 **`flash_attn`**；以及 **`pointcept.models.utils.structure.Point`** |

---

## 4. 配置文件层面的实际差异（ScanNet 语义分割）

- **PTv1**：`model.backbone` 为单层 dict，`type=PointTransformer-Seg50`，`in_channels` 与 `num_classes` 与数据一致即可；通常 **`DefaultSegmentor`** + 单一 `CrossEntropyLoss`。
- **PTv2**：`type=PT-v2m2`（或 v2m1），需配置 **多阶段通道、grid_sizes、GVA 的 groups/neighbours** 等；可选 **AMP**（`enable_amp`）。
- **PTv3**：`type=PT-v3m1`，`model.type=DefaultSegmentorV2`，常带 **Lovasz** 等附加 `criteria`；需关注 **`in_channels`（如 6）**、**patch 尺寸** 与 **`enable_flash`** 是否与当前 **CUDA / 显存** 匹配；否则需在配置或导出权重目录的 `config.py` 中 **关闭 Flash** 并 **减小 patch**。

---

## 5. 如何选择

- **复现经典、结构最简单**：可从 **PTv1** 配置入手，便于对照论文与 `point_transformer_seg.py`。
- **平衡精度与 24GB 级显存**：**PTv2 v2m2** 在 Pointcept 文档中常为推荐默认之一。
- **追求 SOTA 与大规模场景、且环境支持 FlashAttention / 大显存**：**PTv3**，并优先使用官方发布的 **配置文件 + 权重**（如 Hugging Face `PointTransformerV3`）。

---

## 6. 引用

请以各论文与 Pointcept 官方 README 为准：

- Point Transformer（PTv1）  
- Point Transformer V2  
- Point Transformer V3  
- [Pointcept](https://github.com/Pointcept/Pointcept)

本仓库根目录 **`README.md`** 中亦有论文链接与运行命令索引。
