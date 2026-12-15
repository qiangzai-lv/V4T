# ScanNet 联合训练

在仓库根目录运行，使用原来的 mmcv Python 3.11 环境。工具脚本将可训练的 VGGT-Omega 和其 training 目录放在模块搜索路径前面。依赖默认来自 work_dirs/omega_train_env，可用 OMEGA_DEPS 指向其他安装目录。只加载可信的本地训练快照。

## 启动

```bash
export PATH=/mnt/sfs_turbo/l50062047_back/conda/mmcv/bin:$PATH
tmux -L v4t_joint new-session -d -c "$PWD" -s igdet_joint 'PATH=/mnt/sfs_turbo/l50062047_back/conda/mmcv/bin:$PATH ASCEND_RT_VISIBLE_DEVICES=1,3,4,5,6,7 HCCL_IF_BASE_PORT=57200 HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto bash tools/joint.sh -m torch.distributed.run --standalone --nproc-per-node=6 tools/train.py configs/igdet/igdet_scannet_joint.py --launcher pytorch --work-dir work_dirs/igdet_scannet_joint_norepeat --cfg-options train_dataloader.num_workers=3 val_dataloader.num_workers=2 default_hooks.logger.interval=5'
```

使用独立 tmux 服务，查看会话可执行 `tmux -L v4t_joint attach -t igdet_joint`。请在 6 卡可用、通信端口未被占用时启动。使用 BF16 的 Encoder 和重建分支，检测与损失使用 FP32。无需再传 --amp。首次训练默认从 Query XYZ 完整快照 checkpoint_27.pt 初始化，检测模块新建。更换起点使用 --cfg-options model.vggt_omega_checkpoint=/path/to/query.pt。恢复联合任务则沿用 MMEngine 的 --resume，PyTorch 2.7 下仅对可信的本地快照在恢复命令前设置 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1。

## 数据与参数

- 训练直接使用 ScanNet 训练集，每卡 1 场景、200 epoch 和余弦调度。每轮步数取 DataLoader 长度，6 卡训练时为 201 步，包含分布式采样器的补齐样本。每轮结束后验证一次。全部 40 帧共享一次 Encoder，输入 512×384，GT 点云 FPS 生成 256 个检测锚点。
- 同一场景在 640×480 画布上共享轻微裁剪。相机矩阵从 OpenCV 整数中心转换到以图像左上角为原点的像素中心约定，投影和 Query 均以 (x+0.5)/W、(y+0.5)/H 表示。GT 框保留。深度只读 10 帧。
- 第 0 帧为参考帧，另取 5 帧分层全局样本、4 帧按参考深度投影入视野比例及基线排序的候选。共视排序只用于提名，实际 Track 由目标深度检查。每帧 352 个网格、96 个边界、64 个轨迹槽，缺失时按 Query XYZ 的有效像素补齐策略处理。
- 40 帧相机参与监督，10 帧有效深度点统一确定重建尺度，检测保留场景点云尺度。前 10% 实际训练进度用 GT 焦距，之后用预测焦距。共享投影、六层可变形注意力和 FFN。训练总损失为检测六层损失之和加上 Query XYZ 原加权目标，分量不会重复求和。
- AdamW 初始学习率为检测 2.5e-4、LoRA 和共享解码器 1e-5、相机 3e-6、XYZ 输出层 5e-6。保留 V4T 全局梯度裁剪 35。

## 检查与验证

```bash
bash tools/joint.sh tools/test_joint.py
ASCEND_RT_VISIBLE_DEVICES=7 bash tools/joint.sh -u tools/check_joint.py --steps 12
tensorboard --logdir work_dirs/igdet_scannet_joint_norepeat
```

第二条命令只在一个真实样本上更新内存中的参数，分别报告梯度范数、共享层梯度余弦以及同样本短程拟合。step 行依次为迭代索引、检测目标、重建目标、稀疏 AbsRel、δ₁.₂₅ 比例、相机损失、有效轨迹对数和裁剪前总梯度范数。最后切换预测焦距，检查检测推理。

如需快速复核可信联合快照，下面的命令会只读验证覆盖 18 类的三个检测场景和一组重建视图，并核对两种加载方式得到的可训练 Omega 权重。独立验证关闭保存最佳模型的 Hook，因为该 Hook 需要由训练循环初始化。

```bash
ASCEND_RT_VISIBLE_DEVICES=7 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 bash tools/joint.sh tools/check_joint.py --checkpoint work_dirs/igdet_scannet_joint_norepeat/epoch_1.pth
```

每轮 MMEngine 验证先跑 ScanNet Val 检测 64 视图，再按原 Query XYZ 固定协议验证 30 个场景，每场景 3 组，每组 10 帧，seed 42。关注 loss、loss_det、loss_recon、mAP_0.25、mAP_0.50 和 recon/ 下的深度、位姿、尺度指标。重建独立评测直接使用联合 checkpoint 中的 Omega 权重，不依赖检测 GT。

```bash
ASCEND_RT_VISIBLE_DEVICES=7 bash tools/joint.sh vggt-omega_train/eval/scannet.py \
  work_dirs/igdet_scannet_joint_norepeat/epoch_1.pth work_dirs/igdet_scannet_joint_norepeat/recon_1.json \
  --root data/ScanNet_processed_v2 --query-xyz --amp bfloat16 \
  --frames work_dirs/vggt_omega_scannet_query_xyz/validation/frames.json
```
