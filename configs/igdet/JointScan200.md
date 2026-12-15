# ScanNet200 与 3RScan Native 联合训练

使用 `igdet_scannet200_3rscan_qwen3_06b.py`。训练集有 1,201 个 ScanNet 扫描和 1,177 个非空 3RScan 扫描，合计 52,762 个框。验证集使用两个数据集各自的官方验证划分，共 312 + 157 个扫描。3RScan 使用原生 Mesh、RGB-D、相机标定和官方场景分组。目录名中的 embodiedscan 沿用本地存储布局，训练没有读取 EmbodiedScan GT。

类别 0–197 沿用本项目的 ScanNet200 检测顺序。198 为 carpet，199 为 vase。3RScan 的 483 个训练类别名在映射后提供 143 类监督。每个来源的分类损失和预测只使用该来源支持的类别。这个掩码无法处理同一类别内部的漏标。

## 已有标注时直接训练

在 V4T 根目录执行。默认读取散文件，图像位于 `data/embodiedscan/scannet/posed_images` 和 `data/embodiedscan/3rscan`。用 `V4T_DATA_ROOT` 指定包含 `joint200/` 的目录。TAR 模式只需要联合标注包、文本特征、VGGT 权重和 TAR 数据。

```bash
export V4T_DATA_ROOT="$PWD/data/embodiedscan"
export V4T_TAR_ROOT="$PWD/data/embodiedscan_packed_v1"
export V4T_TAR_READ_MODE=pread
bash tools/dist_train.sh configs/igdet/igdet_scannet200_3rscan_qwen3_06b.py 8
```

在 OBS 挂载环境设置 `V4T_TAR_ROOT` 为包含 manifest.json 的 packed_v1 挂载目录，再使用以下环境变量。缓存目录应位于各训练节点的本地磁盘。容量按节点计算，默认 96 GiB。下面示例使用 1 TiB，并预留 20 GiB。

```bash
export V4T_TAR_READ_MODE=full
export V4T_TAR_CACHE_ROOT=/tmp/v4t-cache
export V4T_TAR_CACHE_GB=1024
export V4T_TAR_CACHE_RESERVE_GB=20
```

清除 `V4T_TAR_CACHE_ROOT` 可关闭缓存，清除 `V4T_TAR_ROOT` 可切换至散文件。数据根目录和 TAR 根目录可以独立设置。迁移时复制整个 `joint200/`、`data/pretrain/text_embeddings/scannet200_3rscan_qwen3_0.6b_1024.pth` 和 `data/pretrain/vggt_omega_1b_512.pt`，无需上传原始点云。

## 从原始数据重新生成

只在目标子目录不存在时执行。ScanNet200 需要已有 MVOD 检测标注和 points/*.bin。3RScan 需要官方 3RScan.json 及每个扫描的 semseg.v2.json、实例 PLY 和解压后的 sequence。文本生成环境还需安装支持 Qwen3 的 transformers，并准备本地 Qwen3-Embedding-0.6B。保留旧特征需指定下方的 198 类前缀文件。

```bash
python -m tools.dataset_converters.prepare_scannet200_scales
python -m tools.dataset_converters.three_rscan_native
python tools/generate_text_embeddings.py \
    --config configs/igdet/igdet_scannet200_3rscan_qwen3_06b.py \
    --reuse-prefix data/pretrain/text_embeddings/scannet200_198_qwen3_0.6b_1024.pth
```

## 评估

分别查看 `joint_scan/scannet/mAP_0.25`、`joint_scan/3rscan/mAP_0.25` 和对应的 0.50 指标。每个来源仅对验证集有 GT 的类别求均值。最佳权重指标 `joint_scan/mAP_0.25` 为两个来源的 mAP 等权平均。Head、Common、Tail 沿用 ScanNet200 的分组，不包含新增两类。

```bash
python -m pytest -q igdet/test_joint_scan.py igdet/test_scene_tar.py \
    tools/dataset_converters/test_three_rscan_native.py
```
