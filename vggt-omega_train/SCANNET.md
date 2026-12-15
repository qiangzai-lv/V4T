# VGGT-Omega 1B 在 ScanNet 上微调

从 V4T 根目录运行。使用本机 mmcv 环境和 work_dirs/omega_train_env 内的补充包。默认读取 data/pretrain/vggt_omega_1b_512.pt 和 data/ScanNet_processed_v2 下的 train、val MVOD 索引、posed_images、深度 PNG、depth_shift.txt 及位姿。无需转换 EXR。

```bash
export PYTHON=/mnt/sfs_turbo/l50062047_back/conda/mmcv/bin/python
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash vggt-omega_train/scripts/train_scannet.sh
```

启动前确认设备空闲。脚本按可见卡数创建进程，训练和轮末验证默认共用全部 8 张卡。torchrun 使用独立 rendezvous，HCCL_IF_BASE_PORT 默认为 52100，若与其他任务冲突可通过环境变量调整。

## 训练与续训

- 配置见 training/config/scannet_lora_ft.yaml。使用全部 1201 条训练扫描，每卡每步抽一个序列，4 至 16 帧，512×384。20 轮，每轮 500 步。轮次按更新步数定义。
- Camera Head 和 Dense Head 全量更新。冻结原始聚合器，在帧内和跨帧分支的第 3、4、10、11、16、17、22、23 层（从 0 开始）的 qkv 和 proj 加 LoRA，rank 8、alpha 16。两个头的峰值学习率为 1e-5，LoRA 为 1e-4，前 5% 预热，随后余弦下降。
- 保留相机、深度、点云和一致性损失。ScanNet 标记为真实数据，遵循原配置对合成数据辅助项的限制。
- 同一命令自动从 work_dirs/vggt_omega_scannet_lora_ft/checkpoints/checkpoint.pt 恢复到下一轮。新实验追加 exp_name=新的目录名。保留每轮完整快照，按每份约 6.1 GiB，建议预留 150 GiB。
- 启动时及每轮结束在 30 个固定验证场景上评估，每场景 3 组，每组 10 帧。validation/frames.json 保存抽帧，validation/metrics.csv 保存历史，step 0 作为基线。best_geometry.pt 按整组共享尺度的 GroupAbsRel 最低选取，best_depth.pt 按逐帧 AbsRel 最低选取，best_pose.pt 按 AUC@3 最高选取。三者仅保存可训练权重和构建配置，需保留原始预训练文件。

## 导出与评测

接续上面的环境变量，从 V4T 根目录执行。也可用 checkpoints/checkpoint.pt 替换 best_geometry.pt 导出最后一轮。

```bash
cd vggt-omega_train/training
export PYTHONPATH="$PWD/..:$PWD:${OMEGA_DEPS:-$PWD/../../work_dirs/omega_train_env}${PYTHONPATH:+:$PYTHONPATH}"
run=../../work_dirs/vggt_omega_scannet_lora_ft
"$PYTHON" ../scripts/export_lora.py "$run/best_geometry.pt" "$run/merged.pt"
export ASCEND_RT_VISIBLE_DEVICES=3
"$PYTHON" -m eval.scannet "$run/merged.pt" "$run/val312.json"
"$PYTHON" -m eval.scannet "$run/merged.pt" "$run/test50.json" \
    --frames ../../work_dirs/omega_scannet50_1b/frames.json
```

独立评测默认 FP16。复核训练时的验证分数可用 --amp bfloat16 --frames "$run/validation/frames.json"。完整验证集共 312 条扫描，936 组。Test-50 仅用于最终报告，使用已有的固定清单。比较微调前后的结果时使用相同清单、精度和预处理。

## 测试与依赖

在上述 training 目录及 PYTHONPATH 下运行 `"$PYTHON" ../tests/test_scannet_ft.py`。短测请使用独立目录，以免混入正式训练。

```bash
ASCEND_RT_VISIBLE_DEVICES=5,7 bash ../scripts/train_scannet.sh \
  exp_name=omega_quick_check max_epochs=1 limit_train_batches=2 \
  data.train.num_workers=2 validation.scenes=2 validation.groups=1 checkpoint.save_freq=0
```

本机已准备补充包。若在相同 torch、torch_npu 和 mmcv 环境中重建这些依赖，可在 training 目录执行以下命令。torchvision 版本需匹配本机 torch。

```bash
export OMEGA_DEPS="$PWD/../../work_dirs/omega_train_env"
"$PYTHON" -m pip install --target "$OMEGA_DEPS" --no-deps --no-build-isolation \
  torchvision==0.22.1 hydra-core==1.3.2 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
  fvcore==0.1.5.post20221221 wcmatch==10.0 bracex==2.5.post1 yacs==0.1.8 \
  iopath==0.1.10 portalocker==2.10.1
```
