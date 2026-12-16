# ScanNet200、3RScan Native 与 GraspClutter6D 联合检测

配置 `igdet_joint243_qwen3_06b.py` 继承 `igdet_scannet200_3rscan_qwen3_06b.py`。沿用 512 个 query、加速的 recon_attn_fps、真实相机、1 对 1 匹配、RepeatDataset 6 次和学习率预热。原两个来源的场景、标签和采帧方式保持不变。训练随机取 40 帧，验证时室内场景均匀取 64 帧，GraspClutter6D 取全部有效帧，每帧一次。

## 数据与划分

| 来源 | 训练场景 | 训练框 | 验证场景 | 验证框 | 有效类别 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ScanNet200 | 1,201 | 29,627 | 312 | 7,967 | 198 |
| 3RScan Native | 1,177 | 23,135 | 157 | 3,105 | 143 |
| GraspClutter6D | 800 | 11,677 | 100 | 1,459 | 61 |
| 全部 | 3,178 | 64,439 | 569 | 12,531 | 243 |

GraspClutter6D 另有 100 个测试场景和 1,459 个框，仅在 test_dataloader 使用。场景清单保存在 `tools/dataset_converters/graspclutter6d_splits.txt`。对场景内模型 ID 排序，保留重复次数，将组合相同的场景归为同一组。按种子 1215 分组并平衡类别后固定清单。930 个组合均未跨集合，每个集合均有全部 200 款物体。这套划分衡量同款物体在新场景中的检测能力，不能用作官方未见物体测试。

`igdet/graspclutter6d_classes.py` 保留原检测类别 0–199，GraspClutter6D 复用 18 类，追加 43 类至 200–242。按来源限制分类损失和预测，避免把该来源未标注的类别作为负样本。掩码不使用当前场景的 GT。推理不提供 valid_class_mask 时开放 243 类。

实物名称采用项目映射，保留 model_id 和场景内 instance_id，便于按模型复核。以下 16 个 ID 的语义仍建议结合实拍确认，涉及 1,182 个实例。

```text
43 52 70 72 74 85 89 119 121 122 161 180 185 186 188 189
```

## 坐标系和质量检查

当前发布数据的 cam_R_w2c 和 cam_t_w2c 实测表示相机到世界的变换。将毫米换算为米，按 T_world_obj = T_world_camera × T_camera_obj 合成各帧世界位姿，检查同一场景中实例顺序和跨帧一致性。使用一致帧中的真实刚体变换，将模型网格凸包顶点变换到世界系，按各轴极值构造紧致 AABB。六维标注是几何中心和三轴边长，加载时使用 origin=(0.5, 0.5, 0.5)。

深度按每帧的 depth_scale 计算，单位为米，换算公式为 raw × depth_scale / 1000。四个传感器各取两帧估计场景尺度。52,000 帧中排除 18 帧位姿异常、20 帧可见性实例数不一致和 1 帧 8 位深度异常。保留 51,961 帧，明细见 `joint243/excluded_frames.json`。原始数据不变。

## 训练与评估

在 V4T 根目录使用已生成的标注。数据根目录应同时包含 joint200 和 joint243。默认读取散图，GraspClutter6D 路径为 `graspclutter6d/scenes/000000/rgb/000001.png` 等。可按 [JointScan200](JointScan200.md) 设置 V4T_TAR_ROOT、读取方式和本地缓存。旧两源 TAR 清单可与 GraspClutter6D 的散图混用。若清单已包含该来源，就要求相应场景均可从 TAR 读取。远端训练时应同步可访问的图像或完整 TAR，只有本地软链接无法提供数据。

```bash
export V4T_DATA_ROOT="$PWD/data/embodiedscan"
bash tools/dist_train.sh configs/igdet/igdet_joint243_qwen3_06b.py 8
```

使用 243 类的模型权重进行独立测试。旧 200 类训练检查点中的文本特征维度不同，不能直接续训。

```bash
bash tools/dist_test.sh configs/igdet/igdet_joint243_qwen3_06b.py "$CHECKPOINT" 8
```

训练期间验证的 `joint_scan/mAP_0.25` 是三个来源等权平均，用于保存最佳模型。`joint_scan/indoor/mAP_0.25` 保留原两个来源的等权平均。GraspClutter6D 单独统计 shared、added 和 single_model 分组，其中单款物体类别与前两组有交集。各项同时提供 IoU 0.50 指标。独立测试时只评估 GraspClutter6D 的 100 个留出场景。

## 重新生成标注与特征

先按 [JointScan200](JointScan200.md) 准备原始两源数据和 200 类特征。在 data/GraspClutter6D 已解压的情况下，以下命令供新环境使用。转换器拒绝覆盖原目录，可用 --output 指定另一个空闲路径。生成特征需本地 Qwen3-Embedding-0.6B 权重和支持 Qwen3 的 transformers。已生成特征的环境可直接训练。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
test -e data/embodiedscan/graspclutter6d || ln -s ../GraspClutter6D data/embodiedscan/graspclutter6d
python -m tools.dataset_converters.graspclutter6d --workers 12
python tools/generate_text_embeddings.py \
    --config configs/igdet/igdet_joint243_qwen3_06b.py \
    --reuse-prefix data/pretrain/text_embeddings/scannet200_3rscan_qwen3_0.6b_1024.pth
python -m pytest -q igdet/test*.py tools/dataset_converters/test_three_rscan_native.py
```

转换器输出每个集合的 grasp_infos 和 grasp_scales，另存类别映射、清单、异常帧和覆盖统计。文本特征保存在 `data/pretrain/text_embeddings/joint243_qwen3_0.6b_1024.pth`，前 200 行复用已有特征。
