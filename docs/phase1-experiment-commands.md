# 第 1 期数据 EfficientAD 实验命令

本文对应当前已经整理完成的第 1 期数据。服务器配置阶段只同步数据、代码、配置和清单，不执行训练、推理、测速或 GPU smoke test。命令中的说明使用中文，命令本身和数据集名称使用英文，便于直接复制执行。

## 1. 数据和训练规则

| 项目 | 设置 |
|---|---|
| 项目目录 | `/data/jch/projects/efficientad_braid` |
| 独立 Python | `/data/jch/envs/efficientad/bin/python` |
| 原始数据 | `/data/jch/datasets/braid_defect/raw/phase1` |
| synthetic NG 实验视图 | `/data/jch/datasets/braid_defect/processed/phase1` |
| EfficientAD 数据视图 | `/data/jch/datasets/braid_defect/phase1` |
| 清单目录 | `/data/jch/datasets/braid_defect/efficientad/phase1_sample{1,2,3,4}` |
| 教师权重 | `/data/jch/models/efficientad/teacher_{small,medium}.pth` |
| penalty 图像 | `/data/jch/datasets/imagenette2/train` |
| 输出目录 | `/data/jch/outputs/efficientad/<sample>/<model>/<run>` |

当前本地数据统计如下：

| 数据集 | OK | 真实 NG | synthetic_NG | 总数 | 尺寸 |
|---|---:|---:|---:|---:|---|
| `phase1_sample1` | 104 | 33 | 0 | 137 | 2448×800 |
| `phase1_sample2` | 310 | 0 | 16 | 326 | OK: 2448×1718；raw synthetic NG: 1200×896 / 1448×1086 |
| `phase1_sample3` | 221 | 11 | 0 | 232 | 2448×1718 |
| `phase1_sample4` | 169 | 0 | 9 | 178 | OK: 2448×1718；raw synthetic NG: 1448×1086 / 1497×1051 |

训练规则：

- 训练集只使用 `OK` 图像。
- `OK` 图像按约 `70% train / 15% calibration / 15% test` 划分；同一采集序列应保持在同一分区。
- 所有真实 `NG` 和 `synthetic_NG` 图像只进入 `test`，不进入训练或阈值校准。
- 每个样品单独建立 manifest。Sample 1 与 Samples 2–4 的图像高度不同，不能放进同一个 manifest。
- Sample 2 和 Sample 4 的 raw `synthetic_NG` 尺寸不一致。为满足当前 EfficientAD manifest 的统一尺寸约束，只在 `processed/phase1` 生成测试用派生视图，将它们双线性缩放到对应 OK 图像的 2448×1718；`raw/phase1` 永不修改，原始文件名和数量保持不变。
- 以 test split 报告准确率，以全量唯一图像单独报告吞吐量；两者不混淆。

按当前数量、未额外提供 `groups_file` 时，预计正常图像分区如下。若后续按采集批次设置分组，实际数量以 `prepare` 输出为准。

| 数据集 | train OK | calibration OK | test OK | test NG |
|---|---:|---:|---:|---:|
| `phase1_sample1` | 72 | 15 | 17 | 33 |
| `phase1_sample2` | 217 | 46 | 47 | 16 synthetic |
| `phase1_sample3` | 154 | 33 | 34 | 11 |
| `phase1_sample4` | 118 | 25 | 26 | 9 synthetic |

## 2. 登录和 GPU 检查

```bash
ssh gpu
cd /data/jch/projects/efficientad_braid
nvidia-smi
```

下面的 `--gpu 0` 只是示例。每次运行前先检查 GPU 占用，把末尾数字改成允许使用的物理 GPU 编号。所有训练、smoke、推理和测速命令都把 `--gpu N` 放在最后。启动器会把物理编号转换为 GPU UUID，并让程序只看到所选的一张卡；程序最后会输出 `[END]`，包括物理编号、UUID 和退出码。

## 3. 第一次配置：创建英文数据视图

原始数据位于 `raw/phase1`，实验代码通过软链接读取 `OK` 和异常目录，不复制原始图片。先生成 Sample 2/4 的独立测试异常视图，再创建英文数据视图。该步骤不训练模型：

```bash
cd /data/jch/projects/efficientad_braid
/data/jch/envs/efficientad/bin/python scripts/prepare_phase1_anomaly_views.py \
  --source-root /data/jch/datasets/braid_defect/raw/phase1 \
  --output-root /data/jch/datasets/braid_defect/processed/phase1 \
  --sample phase1_sample2 --sample phase1_sample4
```

然后只需执行一次：

```bash
cd /data/jch/projects/efficientad_braid
mkdir -p /data/jch/datasets/braid_defect/phase1
mkdir -p /data/jch/datasets/braid_defect/phase1/phase1_sample1
mkdir -p /data/jch/datasets/braid_defect/phase1/phase1_sample2
mkdir -p /data/jch/datasets/braid_defect/phase1/phase1_sample3
mkdir -p /data/jch/datasets/braid_defect/phase1/phase1_sample4
ln -sfn /data/jch/datasets/braid_defect/raw/phase1/phase1_sample1/OK /data/jch/datasets/braid_defect/phase1/phase1_sample1/normal
ln -sfn /data/jch/datasets/braid_defect/raw/phase1/phase1_sample1/NG /data/jch/datasets/braid_defect/phase1/phase1_sample1/anomaly
ln -sfn /data/jch/datasets/braid_defect/raw/phase1/phase1_sample2/OK /data/jch/datasets/braid_defect/phase1/phase1_sample2/normal
ln -sfn /data/jch/datasets/braid_defect/processed/phase1/phase1_sample2/synthetic_NG /data/jch/datasets/braid_defect/phase1/phase1_sample2/anomaly
ln -sfn /data/jch/datasets/braid_defect/raw/phase1/phase1_sample3/OK /data/jch/datasets/braid_defect/phase1/phase1_sample3/normal
ln -sfn /data/jch/datasets/braid_defect/raw/phase1/phase1_sample3/NG /data/jch/datasets/braid_defect/phase1/phase1_sample3/anomaly
ln -sfn /data/jch/datasets/braid_defect/raw/phase1/phase1_sample4/OK /data/jch/datasets/braid_defect/phase1/phase1_sample4/normal
ln -sfn /data/jch/datasets/braid_defect/processed/phase1/phase1_sample4/synthetic_NG /data/jch/datasets/braid_defect/phase1/phase1_sample4/anomaly
```

## 4. 第一次配置：生成 manifest

每个样品只需生成一次 manifest。`prepare` 只读取数据、划分正常图像并估计 ROI，不训练模型；如果目标 manifest 已存在，不要覆盖，改用新的工作目录并同步更新命令中的路径。

```bash
cd /data/jch/projects/efficientad_braid
/data/jch/envs/efficientad/bin/python run.py prepare --config configs/phase1_sample1_small.json --data-root /data/jch/datasets/braid_defect/phase1 --work-dir /data/jch/datasets/braid_defect/efficientad/phase1_sample1
/data/jch/envs/efficientad/bin/python run.py prepare --config configs/phase1_sample2_small.json --data-root /data/jch/datasets/braid_defect/phase1 --work-dir /data/jch/datasets/braid_defect/efficientad/phase1_sample2
/data/jch/envs/efficientad/bin/python run.py prepare --config configs/phase1_sample3_small.json --data-root /data/jch/datasets/braid_defect/phase1 --work-dir /data/jch/datasets/braid_defect/efficientad/phase1_sample3
/data/jch/envs/efficientad/bin/python run.py prepare --config configs/phase1_sample4_small.json --data-root /data/jch/datasets/braid_defect/phase1 --work-dir /data/jch/datasets/braid_defect/efficientad/phase1_sample4
```

## 5. EfficientAD-S：正式实验前测试

### 5.1 Preflight

`preflight` 检查配置、manifest、原图 SHA-256、教师权重、penalty 数据和单卡 CUDA 可见性，不训练模型：

```bash
bash scripts/phase1.sh preflight phase1_sample1 --model small --gpu 0
bash scripts/phase1.sh preflight phase1_sample2 --model small --gpu 0
bash scripts/phase1.sh preflight phase1_sample3 --model small --gpu 0
bash scripts/phase1.sh preflight phase1_sample4 --model small --gpu 0
```

### 5.2 Smoke test

`smoke` 执行 20 步短训练、正常校准、独立测试推理和 2 张预热/5 张计时。smoke 结果只用于发现配置或运行错误，不用于正式指标：

```bash
bash scripts/phase1.sh smoke phase1_sample1 --model small --run smoke001 --gpu 0
bash scripts/phase1.sh smoke phase1_sample2 --model small --run smoke001 --gpu 0
bash scripts/phase1.sh smoke phase1_sample3 --model small --run smoke001 --gpu 0
bash scripts/phase1.sh smoke phase1_sample4 --model small --run smoke001 --gpu 0
```

## 6. EfficientAD-S：正式训练

S 模型默认使用 70,000 steps、batch size 1、seed 42。四个样品分别训练；训练阶段只读取各自 manifest 中的 `OK/train` 图像，异常图像不会参与优化：

```bash
bash scripts/phase1.sh train phase1_sample1 --model small --run exp001 --gpu 0
bash scripts/phase1.sh train phase1_sample2 --model small --run exp001 --gpu 0
bash scripts/phase1.sh train phase1_sample3 --model small --run exp001 --gpu 0
bash scripts/phase1.sh train phase1_sample4 --model small --run exp001 --gpu 0
```

checkpoint 路径分别为：

```text
/data/jch/outputs/efficientad/phase1_sample1/small/exp001/checkpoint.pt
/data/jch/outputs/efficientad/phase1_sample2/small/exp001/checkpoint.pt
/data/jch/outputs/efficientad/phase1_sample3/small/exp001/checkpoint.pt
/data/jch/outputs/efficientad/phase1_sample4/small/exp001/checkpoint.pt
```

## 7. EfficientAD-S：最终推理和测速

`infer-benchmark` 先使用完整 test split 推理并保存指标、逐图分数、异常图和热力图，再执行原图测速：

```bash
bash scripts/phase1.sh infer-benchmark phase1_sample1 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample2 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample3 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample4 --model small --run exp001 --report report001 --gpu 0
```

如果需要分开运行，使用下面的对应命令替代上面的合并命令：

```bash
bash scripts/phase1.sh infer phase1_sample1 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh benchmark phase1_sample1 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer phase1_sample2 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh benchmark phase1_sample2 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer phase1_sample3 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh benchmark phase1_sample3 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer phase1_sample4 --model small --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh benchmark phase1_sample4 --model small --run exp001 --report report001 --gpu 0
```

默认测速为 50 张预热、500 张计时；样品图像不足 500 张时程序按实现逻辑循环取样。测速包含解码、ROI、切片、模型、CPU 回拼和评分，不包含模型加载、相机、PLC 和结果文件写出。

## 8. EfficientAD-M：完整命令

S 模型通过 preflight、smoke 和正式推理测速后，再使用相同 manifest 进行 M 模型对照。small 和 medium 的输出目录相互隔离：

```bash
bash scripts/phase1.sh preflight phase1_sample1 --model medium --gpu 0
bash scripts/phase1.sh preflight phase1_sample2 --model medium --gpu 0
bash scripts/phase1.sh preflight phase1_sample3 --model medium --gpu 0
bash scripts/phase1.sh preflight phase1_sample4 --model medium --gpu 0
bash scripts/phase1.sh smoke phase1_sample1 --model medium --run smoke001 --gpu 0
bash scripts/phase1.sh smoke phase1_sample2 --model medium --run smoke001 --gpu 0
bash scripts/phase1.sh smoke phase1_sample3 --model medium --run smoke001 --gpu 0
bash scripts/phase1.sh smoke phase1_sample4 --model medium --run smoke001 --gpu 0
bash scripts/phase1.sh train phase1_sample1 --model medium --run exp001 --gpu 0
bash scripts/phase1.sh train phase1_sample2 --model medium --run exp001 --gpu 0
bash scripts/phase1.sh train phase1_sample3 --model medium --run exp001 --gpu 0
bash scripts/phase1.sh train phase1_sample4 --model medium --run exp001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample1 --model medium --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample2 --model medium --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample3 --model medium --run exp001 --report report001 --gpu 0
bash scripts/phase1.sh infer-benchmark phase1_sample4 --model medium --run exp001 --report report001 --gpu 0
```

## 9. 输出和结果解释

每个样品的主要输出位于对应的 `<run>` 目录：

- `<report>_evaluation/summary.json`：test split 的 image AUROC/AP、阈值、误报和漏检等。
- `<report>_evaluation/image_scores.csv`：逐图标签、异常分数和判定。
- `<report>_evaluation/*_overlay.jpg`、`*_map.npy`：可视化和异常图。
- `<report>_benchmark.json`：原图延迟均值、P50/P95/P99、平均 FPS 和切片数。

准确率应按四个样品分别报告，再计算 macro average。Sample 2 和 Sample 4 的异常是 `synthetic_NG`，应单独标明，不能与真实 NG 混成同一结论。全量图片测速可以包含 train、calibration 和 test，但正式准确率只使用 test split，避免把训练图像当作独立测试证据。

实验前记录：

```bash
git rev-parse HEAD
nvidia-smi
/data/jch/envs/efficientad/bin/python --version
```

不要整块粘贴全部命令；先确认 preflight，再运行 smoke，最后运行正式训练和推理测速。失败的 run 使用新的编号，例如 `smoke002` 或 `exp002`，不要覆盖已有输出。


