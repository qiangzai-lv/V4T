# Joint246 四源联合检测

[训练配置](igdet_joint246_qwen3_06b.py) 继承 [Joint243](Joint243.md)。原有三个来源沿用原标注，HouseCat6D 单独存放在 `data/embodiedscan/joint246`。保留 512 个 query、加速的 recon_attn_fps、真实相机、1 对 1 匹配、学习率预热和外层 RepeatDataset 6 次。

## HouseCat6D 的原始划分

| 集合 | 场景 | 帧 | 框 | 独立物体模型 | teapot | drinking glass | beverage can |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 34 | 20,529 | 204 | 124 | 21 | 18 | 9 |
| val | 2 | 1,403 | 20 | 20 | 2 | 2 | 0 |
| test | 5 | 2,929 | 50 | 50 | 5 | 5 | 1 |

194 个模型在三个集合之间无重叠。[类别映射](../../igdet/housecat6d_classes.py) 将 10 个原始类按模型细分为 13 个目标类。其中 10 个复用 Joint243，新增类别 ID 243、244、245 对应上表最后三列。纸巾盒和两款矿泉水瓶按模型单独映射，饮料罐与食品罐分开。每个来源用固定的类别掩码计算损失和预测。无来源掩码时允许预测 246 类。

## 采样与评估

- `house_repeat=3` 只将训练集的 34 个 HouseCat6D 场景按 102 个样本参与混合，每次独立随机取 40 帧。联合训练共 3,212 个不同场景，加权后 3,280 个样本、65,051 个框。外层重复后每轮 19,680 个样本，每个 HouseCat6D 场景取 18 次，其他场景取 6 次。类别频次按内层加权后的实例数计算。
- 验证集共 571 个场景，独立测试集为 100 个 GraspClutter6D 和 5 个 HouseCat6D 留出场景。验证、测试均无额外重复。HouseCat6D 均匀取 64 帧，GraspClutter6D 沿用全部有效帧。
- 验证时 `joint_scan/housecat6d/mAP_0.25` 为 HouseCat6D 单独指标，`joint_scan/all_sources/mAP_0.25` 为四源等权平均。由于新增验证集只有两个场景，选最佳权重仍用原三源等权的 `joint_scan/mAP_0.25`。独立测试时主指标为两个测试来源等权平均。上述指标同时报告 IoU 0.50。验证集中没有 beverage can，无法衡量这个类别的 AP。

## AABB 与相机

[转换器](../../tools/dataset_converters/housecat6d.py) 按原始 obj_pose_final 将 OBJ 顶点变换到世界系，以每轴极值构造几何中心和三轴边长，单位为米。读入使用 `origin=(0.5, 0.5, 0.5)`。scene03 两件物体的旋转矩阵略有非正交，保留发布位姿，物体检查容差为 1e-3，相机检查容差为 1e-5。

每帧使用 camera_pose 的相机到世界变换及场景 intrinsics。深度从毫米换算到米，每场景均匀选 8 帧，每帧最多 512 个有效深度点，计算各参考相机的尺度。训练读取 RGB、标注和预计算尺度。投影质检用的 1 cm 容差不改变训练框。

## 在新环境重建

准备 Joint243、已解压的 data/HouseCat6D 和本地 Qwen3-Embedding-0.6B。从仓库根目录执行以下命令。转换器拒绝覆盖现有 joint246，可用 `--output` 指定新目录。文本特征保留原 243 行，只编码新增三类。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
test -e data/embodiedscan/housecat6d || ln -s ../HouseCat6D data/embodiedscan/housecat6d
python -m tools.dataset_converters.housecat6d --workers 8
python tools/generate_text_embeddings.py \
    --config configs/igdet/igdet_joint246_qwen3_06b.py \
    --reuse-prefix data/pretrain/text_embeddings/joint243_qwen3_0.6b_1024.pth
python -m pytest -q igdet/test*.py tools/dataset_converters/test_three_rscan_native.py
```

标注目录包含分集合的 house_infos、house_scales、场景划分、模型映射和统计。模型使用 `data/pretrain/text_embeddings/joint246_qwen3_0.6b_1024.pth`。使用匹配的 246 类检查点续训，避免直接恢复 Joint243 检查点。

## 读取和启动

沿用 [JointScan200](JointScan200.md) 的 V4T_DATA_ROOT、V4T_TAR_ROOT 和缓存设置。清单中完全没有 HouseCat6D 时从数据根下的 `housecat6d/<scene>/rgb/*.png` 读取。清单已有 HouseCat6D 时相应场景必须已打包。远程训练需另行准备远端可用的 PNG 或完整 TAR、标注和特征，本地软链接只用于本机。

```bash
bash tools/dist_train.sh configs/igdet/igdet_joint246_qwen3_06b.py 8
bash tools/dist_test.sh configs/igdet/igdet_joint246_qwen3_06b.py "$CHECKPOINT" 8
```
