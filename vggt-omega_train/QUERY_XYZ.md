# ScanNet Query XYZ

## 模型与监督

配置 `training/config/scannet_query_xyz.yaml` 继承 ScanNet LoRA 配置。初次构建加载 Dense 第六轮的完整 `checkpoint_5.pt`，严格匹配 LoRA，沿用 Aggregator、Camera Head 和 Dense Head 的特征归一化层。其余 Dense 解码器被移除。新建 XYZ 头的 Z 偏置为 1，未做教师蒸馏。Camera Head、Query Head 和 Aggregator LoRA 参与训练。

- 输入 RGB 为 [B,T,3,H,W]，范围 [0,1]，高宽为 16 的倍数。像素中心为 ((x+0.5)/W,(y+0.5)/H)。源帧由索引选择，不额外编码帧号。
- 内容为 9×9 RGB 局部块投影与源帧相机特征之和再归一化。每层将 Fourier UV 位置特征与归一化内容相加，预测采样偏移和权重。6 层解码器各用 4 头，每头每层特征取 4 点。Memory 来自第 4、11、17、23 层（从 0 计），空间分辨率相同。多视图融合在编码器完成，每个 Query 只在源帧采样，Query 间无自注意力。
- 每帧 512 个槽位，包括 16×22 分格随机点、96 个深度边界点（成对、相对跳变超过 5%）、64 个跨帧轨迹槽。优先保留轨迹，按帧去重。缺失位置从其他有效像素补齐，补点不参与轨迹匹配。有效像素不足时对填充位置屏蔽损失。
- 使用完整有效点集归一化后再取 GT。直接回归首帧坐标系 XYZ 和置信度，用预测外参变换到源相机得到带符号 Z。损失包含相机、XYZ、深度与置信度、跨帧 XYZ 残差一致性和 UV 重投影。前 10% 进度采用 GT 内参，之后使用预测焦距并保留 GT 主点。仅 Z > 0.01 参与 UV 损失，负 Z 仍参与 XYZ、深度监督。

## 训练

在 V4T 仓库根目录执行。先确认所选物理卡空闲。脚本默认配置仍为 Dense，以下显式选择 Query。训练计划为 20 轮，每轮上限 500 步，动态采样 4 到 16 帧。固定验证集为 30 个场景，每场景 3 组，每组 10 帧。

```bash
export PYTHON=/mnt/sfs_turbo/l50062047_back/conda/mmcv/bin/python
ASCEND_RT_VISIBLE_DEVICES=1,3,4,5,6,7 OMEGA_CONFIG=scannet_query_xyz \
  bash vggt-omega_train/scripts/train_scannet.sh
```

小规模联调可在启动命令末尾追加以下覆盖项。使用独立实验名以免从正式目录自动续训。

```bash
exp_name=query_xyz_smoke validation.scenes=2 validation.groups=1 data.train.num_workers=2 max_epochs=1 limit_train_batches=3 checkpoint.save_freq=0
```

## 测试与评估

从仓库根目录进入训练目录，沿用上面的 PYTHON。只加载可信本地检查点，训练快照含有需反序列化的配置。独立推理加载完整 Query 快照无需 Dense 文件。精简版 best 权重需要原始 Dense 初始化文件，当前训练器续训也会先构建基础模型。

```bash
cd vggt-omega_train/training
export PYTHONPATH="$PWD/..:$PWD:$PWD/../../work_dirs/omega_train_env${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=3
run=../../work_dirs/vggt_omega_scannet_query_xyz
"$PYTHON" -m unittest discover -s ../tests -v
"$PYTHON" -m eval.scannet "$run/best_geometry.pt" "$run/val.json" --query-xyz --amp bfloat16 --frames "$run/validation/frames.json"
"$PYTHON" ../scripts/profile_query_xyz.py "$run/checkpoints/checkpoint.pt" "$run/validation/frames.json" --repeat 5
```

省略 --frames 时按全部验证场景生成帧组。评估先记录全部原始像素的 NonPositivePct，再把深度下限设为 1e-6，保留失败像素。逐帧中位数对齐可能掩盖尺度和无效深度问题，需同时查看 GroupAbsRel、ScaleDrift 和 NonPositivePct。

## 推理接口

在上述目录和环境中运行。images 与 uv 均为设备上的浮点张量，uv 形状为 [B,T,Q,2]。npu:0 指可见设备列表的第一张卡。

```python
import torch
import torch_npu
from train_utils.query_model import load_query_checkpoint

model = load_query_checkpoint(path).to("npu:0").eval()
with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
    scene = model.encode(images)
    sparse = model.decode_queries(scene, uv)
    view = model.decode_view(scene, 0, uv[:, 0])
    dense = model.predict_dense(scene, chunk_size=4096)
```

sparse 返回 world_points、camera_points、depth、depth_conf 和 pose_enc。view 省去时间维。dense 只保留 pose_enc 和 [B,T,H,W,1] 深度、置信度。需要全图 XYZ 时可对像素网格分块调用 decode_queries。场景缓存仅供同一输入和同一组权重复用。

## 本机联调记录

- 11 项单元测试通过。4、7、10、16 帧真实数据回投归一化 UV 最大绝对误差 1.06e-5，Z 最大绝对误差 5.13e-6。
- 两卡训练 3 步，恢复优化器后续训至第 6 步。两组验证的 NonPositivePct 为 33.58%，GroupAbsRel 为 1.652。短测只验证链路和数值稳定性。
- 固定 4 帧样本做 25 次更新，目标损失 4.513 → 1.359，轨迹一致性损失 0.0066 → 0.0156。此诊断未使用正式学习率预热。
- 共享 NPU，BF16，scene0086_00/group0，10 帧 512×384，预热后 5 次同步计时中位数。编码含相机和 Memory 为 456 ms，缓存后每帧 512 点为 31.7 ms，缓存后全图为 5833 ms。原 Dense 第六轮同组端到端为 909 ms。各阶段单独计时，负载有波动。优先在稀疏应用复用场景缓存，全图解码仍是主要耗时。
- 原始日志保存在仓库下 work_dirs/query_xyz_checks，联调权重仅用于复现测试。
