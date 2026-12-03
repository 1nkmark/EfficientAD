# Phase 0 experiment commands

本文件是两套 Phase 0 数据的完整实验入口。服务器配置阶段不执行下列实验命令；由操作者确认 GPU 空闲后逐项执行。

## 1. 已配置的路径和协议

| 项目 | 路径或设置 |
|---|---|
| 项目 | `/data/jch/projects/efficientad_braid` |
| 独立 Python | `/data/jch/envs/efficientad/bin/python` |
| 数据视图 | `/data/jch/datasets/braid_defect/phase0` |
| 清单 | `/data/jch/datasets/braid_defect/efficientad/phase0_sample{1,2}/manifest.json` |
| 教师权重 | `/data/jch/models/efficientad/teacher_{small,medium}.pth` |
| penalty 图像 | `/data/jch/datasets/imagenette2/train` |
| 输出 | `/data/jch/outputs/efficientad/<sample>/<model>/<run>` |

数据正式名称是 `phase0_sample1`、`phase0_sample2`。英文 `normal` / `anomaly` 目录链接到已有原始数据；不复制图片，旧 DINOv3 路径保持可用。新 manifest 仅重映射路径和数据名称，保留原图 SHA-256、ROI、划分与预处理参数。

| 数据集 | 正常训练 | 正常校准 | 正常测试 | 异常测试 | tiles/原图 |
|---|---:|---:|---:|---:|---:|
| phase0_sample1 | 35 | 7 | 8 | 32 | 15 |
| phase0_sample2 | 70 | 15 | 15 | 26 | 10 |

教师是冻结的预训练 PDN；学生和 AE 从头学习。辅助分支使用 Imagenette v2 full-size 的训练分区，这是 ImageNet 子集实验设置，不声称与完整 ImageNet penalty 完全等价。[数据来源](https://github.com/fastai/imagenette)。环境安装方案使用官方 PyTorch 2.6.0 CUDA 12.4 wheel，与既有 CPU 测试版本一致。[安装来源](https://docs.pytorch.org/get-started/previous-versions/)。环境核验详情保留在本地和服务器的 `.local/`。

## 2. 登录、选择 GPU

```bash
ssh gpu
cd /data/jch/projects/efficientad_braid
nvidia-smi
```

`ssh gpu` 在已配置别名的本机执行；余下命令在服务器执行。下面的 `--gpu 0` 只是示例：**每次运行前检查 GPU 占用，把末尾数字改成允许使用的物理卡编号**。不要因为显存利用率为 0 就判断显卡空闲，还需检查显存和进程。

所有实验入口命令均以 `--gpu N` 结尾。启动器将 nvidia-smi 的物理编号转换为 UUID 并限制为单卡；模型内看到的 `cuda:0` 对应所选物理卡。每条命令结束时显示：

```text
[END] sample=phase0_sample1 action=train physical_gpu=0 uuid=GPU-... exit_code=0
```

失败同样显示编号和非零退出码，后续步骤自动停止。`preflight` 不训练模型；`smoke` 会实际执行短训练与推理。以下命令均未在本次配置阶段运行。

## 3. EfficientAD-S：正式训练前测试

先分别做资源检查和 CUDA 可见性检查：

```bash
bash scripts/phase0.sh preflight phase0_sample1 --model small --gpu 0
bash scripts/phase0.sh preflight phase0_sample2 --model small --gpu 0
```

检查包括配置、全部原始文件哈希、教师哈希、辅助数据重叠、单卡可见性。辅助图像扫描需要时间。成功后再运行短流程：资源检查 → 20 步训练 → 正常校准 → 独立测试集推理 → 预热 2 张、测速 5 张。

```bash
bash scripts/phase0.sh smoke phase0_sample1 --model small --run smoke001 --gpu 0
bash scripts/phase0.sh smoke phase0_sample2 --model small --run smoke001 --gpu 0
```

短流程用于发现运行问题，其指标和测速不用于正式结论。检查 `smoke001/report001_evaluation/` 内热力图、指标和输出形状。若失败，解决报错后使用新编号 `smoke002`，避免覆盖已有输出。

## 4. EfficientAD-S：正式训练

两套数据分别训练，建议顺序执行；每次 70,000 steps，batch=1，seed=42。正式目录与 smoke 分开。

```bash
bash scripts/phase0.sh train phase0_sample1 --model small --run exp001 --gpu 0
bash scripts/phase0.sh train phase0_sample2 --model small --run exp001 --gpu 0
```

完成后的 checkpoint：

```text
/data/jch/outputs/efficientad/phase0_sample1/small/exp001/checkpoint.pt
/data/jch/outputs/efficientad/phase0_sample2/small/exp001/checkpoint.pt
```

训练最后自动进行正常校准并保存固定阈值；不使用测试结果选择 checkpoint。若要重新开始正式实验，使用 `--run exp002`。这些封装命令不自动续训，也不会覆盖已有训练结果。

## 5. EfficientAD-S：最终推理 + 测速

正式训练完成后运行，使用完整测试集推理并保存异常图、热力图及指标，再以原图为单位预热 50 张、计时 500 张：

```bash
bash scripts/phase0.sh infer-benchmark phase0_sample1 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase0.sh infer-benchmark phase0_sample2 --model small --run exp001 --report report001 --gpu 0
```

若需分开执行，可用以下命令**替代上面两条**：

```bash
bash scripts/phase0.sh infer phase0_sample1 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase0.sh benchmark phase0_sample1 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase0.sh infer phase0_sample2 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase0.sh benchmark phase0_sample2 --model small --run exp001 --report report001 --gpu 0
```

重复报告请改为 `--report report002`；程序拒绝覆盖已有评估目录或测速 JSON。

输出文件均在对应 `exp001` 中：

- `report001_evaluation/summary.json`：image AUROC/AP、阈值、误报漏检等。
- `report001_evaluation/image_scores.csv`：逐图标签、分数、判定。
- `report001_evaluation/*_overlay.jpg`、`*_map.npy`：热力图和异常分数图。
- `report001_benchmark.json`：原图延迟均值/p50/p95/p99、平均 FPS、切片数。

500 次计时循环使用有限测试图片，含解码、ROI、所有切片、模型、CPU 回拼和评分，不含相机、PLC、模型加载或结果文件写出；文件缓存会影响解码耗时。这不是 500 张独立采集图，也不是线上部署吞吐。

## 6. EfficientAD-M 对照：完整命令

S 验证完成后再进行 M，对两个样品使用相同 manifest。small/medium 的输出目录隔离。

```bash
bash scripts/phase0.sh preflight phase0_sample1 --model medium --gpu 0
bash scripts/phase0.sh preflight phase0_sample2 --model medium --gpu 0
bash scripts/phase0.sh smoke phase0_sample1 --model medium --run smoke001 --gpu 0
bash scripts/phase0.sh smoke phase0_sample2 --model medium --run smoke001 --gpu 0
bash scripts/phase0.sh train phase0_sample1 --model medium --run exp001 --gpu 0
bash scripts/phase0.sh train phase0_sample2 --model medium --run exp001 --gpu 0
bash scripts/phase0.sh infer-benchmark phase0_sample1 --model medium --run exp001 --report report001 --gpu 0
bash scripts/phase0.sh infer-benchmark phase0_sample2 --model medium --run exp001 --report report001 --gpu 0
```

## 7. 运行顺序与可复现性

不要整块粘贴全部阶段并忽略中间结果。先看 preflight 和 smoke 成功，再做正式训练，最后推理测速。正式长任务可在服务器已有的 tmux/screen 中手动执行；本次没有创建会话、后台任务或定时任务。

实验开始前记录 `git rev-parse HEAD`；训练输出保存配置、教师摘要、manifest 摘要、辅助数据摘要和步数。环境包清单保留在本地和服务器的 `.local/server-requirements.lock.txt`，不进入公开仓库。原始图像和权重均不进入公开仓库。

数据来自连续采集的小样本；当前划分不能证明跨批次泛化。比较 DINOv3 时必须使用相同独立划分，不能直接用旧结果作公平对照。
