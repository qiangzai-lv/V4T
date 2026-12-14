# ScanNet200 物体检测

沿用 ScanNet18 的场景划分、图像、相机、坐标对齐矩阵和尺度点云。以
[SOLE](https://huggingface.co/datasets/onandon/SOLE/tree/main/processed/scannet200)
的实例点云生成轴对齐检测框。类别遵循
[ScanNet200 官方顺序和频率分组](https://github.com/ScanNet/ScanNet/tree/master/BenchmarkScripts/ScanNet200)，
移除 wall 和 floor 后映射到 0–197。这里报告的是场景级 3D AABB 检测 AP，
与官方实例分割 AP 的评估任务不同。

## 数据准备

在项目根目录使用现有训练环境。已有数据无需重复下载。下载和使用数据时请遵守
[ScanNet 许可](https://github.com/ScanNet/ScanNet#scannet-data)。

```bash
hf download onandon/SOLE --repo-type dataset \
  --revision 657131fa32d3009defd951fba7b5fb2038061ba4 \
  --include 'processed/scannet200/train/*.npy' \
  --include 'processed/scannet200/validation/*.npy' \
  --include 'processed/scannet200/train_database.yaml' \
  --include 'processed/scannet200/validation_database.yaml' \
  --include 'processed/scannet200/label_database.yaml' \
  --local-dir data/SOLE

python -m tools.dataset_converters.scannet200_to_mvod
python -m tools.misc.check_scannet200
```

转换器依赖已有的 `data/ScanNet_processed_v2/scannet_infos_{train,val,test}_mvod.pkl`。
输出在同一根目录的 `scannet200/` 下，已有目录不会被覆盖。
SOLE 的第 11 和 12 列分别为原始语义 ID 和实例 ID，实例 0 有效。
对齐所有实例顶点后取 XYZ 极值，得到中心和完整边长。输出前用未过滤的框
一对一匹配原始 18 类框，中心和边长的每一维误差都须不超过 1 mm。
`scene_statistics.csv` 的 matched 表示几何匹配数，retained 表示匹配后仍在
198 类词表且三维尺寸为正的框数。另见 `class_counts.csv` 和 `conversion_report.json`。

## 训练和评估

```bash
# 普通分类头
bash tools/dist_train.sh configs/igdet/igdet_scannet200.py 8

# Qwen3 版需要先生成一次文本特征
python -m tools.generate_text_embeddings --config configs/igdet/igdet_scannet200_qwen3_06b.py
bash tools/dist_train.sh configs/igdet/igdet_scannet200_qwen3_06b.py 8
```

普通分类头使用 256 个 Query，Qwen3 版使用 512 个 Query，每个 GT 匹配一次。验证和本地测试使用 312 个
有标注的验证场景。公开 test 的 100 个场景只保留空标注索引，本地缺少该划分的尺度点云。
整体和 head、common、tail 分组 mAP 按当前评估集有 GT 的类别取平均。
有 GT 但没有预测的类别计 0 分。最优权重按 `scannet200/mAP_0.25` 保存。
