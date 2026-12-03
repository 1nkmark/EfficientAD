# 编带缺陷检测 · EfficientAD

标准 **PDN 教师 + 学生 + 自编码器**，提供数据集1/2 × S/M 四套配置。已有 DINOv3 实验保留在原工作目录，未被替换。

当前两套数据正式命名为 **`phase0_sample1` / `phase0_sample2`**。全套可复制命令见 [Phase 0 实验命令](docs/phase0-experiment-commands.md)。详细环境核验记录保留在本地和服务器的 `.local/`，不进入 Git。新入口支持命令末尾 `--gpu N`，结束时打印物理 GPU 编号与退出状态。下文的 dataset1/2 是早期准备流程，新的服务器实验使用 phase0 配置与命令。

代码参考 [nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD) 的非官方复现，固定版本 `fcab5146f84ae17597044ad5ddf1656ccf805401`；出处及许可证见 [NOTICE](third_party/NOTICE.md)。本项目适配编带数据、切片和实验协议，不声称直接复现论文指标。

## 权重与实验方案

- S：`teacher_small.pth`；M：`teacher_medium.pth`。这是从 ImageNet 预训练 WideResNet-101 蒸馏得到的 PDN 教师，训练编带时冻结。
- 学生和自编码器从随机初始化在编带**正常训练集**上训练。DINOv3 权重不能直接载入 PDN。
- 默认 70,000 steps、batch=1、Adam、lr=1e-4、weight_decay=1e-5。输入固定为 256×256。
- 默认在原始 ROI 上切 512×512、stride=384 的重叠块，再缩放为模型输入；边缘补齐、重叠回拼后，取 ROI 异常图最高 1% 像素均值作为整图分数。小 ROI 用边缘复制补齐。
- `mode=resize` 可作为快速基线，但会压缩微小纹理；复制配置为 `*.local.json` 再修改即可。预处理变更需要新 manifest 和重新训练。
- 先 S 后 M，在相同 manifest 上比较召回、误报、漏检位置和**整张原图**延迟。多切片耗时不能与论文单个 256×256 输入耗时直接比较。

## 数据协议

原图先划分，再切片。默认正常图按文件名排序，连续分配 70% 训练、15% 校准、剩余测试；NG 全部只进最终测试。两个数据集分开建模，S/M 共用各自数据集的 manifest。

| 数据集 | 正常训练 | 正常校准 | 正常测试 | 异常测试 |
|---|---:|---:|---:|---:|
| dataset1 | 35 | 7 | 8 | 32 |
| dataset2 | 70 | 15 | 15 | 26 |

ROI 只从正常训练图估计。生成 `roi_preview.jpg` 供检查；无法可靠估计前景时保留全图。校准用于异常图的 .9/.995 分位缩放及正常分数 .995 阈值，测试集不参与训练、阈值或 checkpoint 选择。切片模式在原图回拼后的正常校准图上估计分位数，是本项目的切片适配，并非原版基准评测流程。

默认连续划分仍不能证明独立采集批次泛化。若掌握批次信息，在配置设置 `groups_file`，该 JSON 是 `{ "相对于data_root的正常图路径": "批次id" }`，必须覆盖全部正常图；批次作为不可分割单位，至少三个批次，比例按批次数近似分配。准备阶段检查解码后像素完全重复，拒绝重复样本。PNG/JPG 统一解码 RGB，但转换格式不能消除原有 JPEG 压缩差异。

正常测试样本很少，报告误报计数；不要将 .995 分位阈值解释为现场 0.5% 误报保证。无像素 mask，不输出 pixel AUROC/IoU/PRO。旧 DINOv3 结果使用正常校准图计算了测试指标，新结果不能直接与旧数字作公平比较；应在新的相同划分上重跑 DINOv3 对照。

## 本地准备

Python 3.12；数据准备只需 `requirements-data.txt`。本次本地验证使用已有运行时，没有配置服务器环境。

从项目根目录运行，假设两组原始数据位于上一层目录：

```powershell
python run.py check --config configs/dataset1_small.json --code-only
python run.py prepare --config configs/dataset1_small.json --data-root .. --work-dir runs/data1
python run.py prepare --config configs/dataset2_small.json --data-root .. --work-dir runs/data2
python -m unittest discover -s tests -v
```

已存在的 manifest 不覆盖。数据移动后用 `--data-root` 指向新位置，manifest 内源路径相对数据根目录，身份校验不依赖绝对根目录。保留 manifest，S/M 训练时共用它；在服务器重新生成时必须核对 manifest 摘要。

## 训练与评估（服务器环境准备后）

下列命令是后续操作说明，本次不会自动执行。先按 GPU 驱动选择 PyTorch wheel，避免修改共享环境。

```bash
# 1. 显式下载教师；校验固定版本的字节数、Git blob，记录 SHA-256。
python run.py download-weights --weights-dir /data/jch/models/efficientad

# 2. 检查数据、教师、PyTorch 和辅助图像资源。
python run.py check --config configs/dataset1_small.json \
  --manifest /data/jch/datasets/braid_defect/efficientad/data1/manifest.json \
  --data-root /data/jch/datasets/braid_defect/raw \
  --weights-dir /data/jch/models/efficientad \
  --penalty-dir /data/jch/datasets/imagenette2/train

# 3. 先做短流程验证，再另建目录做完整训练。
EFFICIENTAD_GPU=0 bash scripts/server_run.sh train \
  --config configs/dataset1_small.json \
  --manifest /data/jch/datasets/braid_defect/efficientad/data1/manifest.json \
  --data-root /data/jch/datasets/braid_defect/raw \
  --work-dir /data/jch/outputs/efficientad/d1_s_smoke \
  --weights-dir /data/jch/models/efficientad \
  --penalty-dir /data/jch/datasets/imagenette2/train --steps 20

# 4. 完整训练去掉 --steps，换独立输出目录。完成后评估并输出热力图。
EFFICIENTAD_GPU=0 bash scripts/server_run.sh evaluate \
  --manifest /data/jch/datasets/braid_defect/efficientad/data1/manifest.json \
  --data-root /data/jch/datasets/braid_defect/raw \
  --checkpoint /data/jch/outputs/efficientad/d1_s/checkpoint.pt \
  --output /data/jch/outputs/efficientad/d1_s/evaluation --save-maps

# 5. 原图 batch=1，含所有切片的解码、预处理、模型、回拼和评分。
EFFICIENTAD_GPU=0 bash scripts/server_run.sh benchmark \
  --manifest /data/jch/datasets/braid_defect/efficientad/data1/manifest.json \
  --data-root /data/jch/datasets/braid_defect/raw \
  --checkpoint /data/jch/outputs/efficientad/d1_s/checkpoint.pt \
  --output /data/jch/outputs/efficientad/d1_s/benchmark.json --warmup 50 --frames 500
```

GPU 0 只是示例，必须先确认空闲物理卡。启动器使用独立 `/data/jch/envs/efficientad/bin/python`，可用 `EFFICIENTAD_PYTHON` 指定；不会复用旧项目的 `PYTHONPATH`。数据根目录需包含配置中的两组中文子目录，现有服务器若不同，应显式调整配置和重新准备数据。

辅助 penalty 参考原版 ImageNet，亦可显式选择 Imagenette 等通用图像并记录来源；更换辅助数据属于实验设置变更。检查和训练启动时扫描辅助图片，拒绝与全部编带实验图片的路径、文件哈希或解码像素完全重叠，并记录辅助集合摘要供续训核对；大辅助集首次扫描需要时间。没有辅助图时，用 `--allow-no-penalty` 替代 `--penalty-dir`，明确作为消融；默认不会静默关闭该分支。训练不需要异常样本标签或像素标注。

中断续训使用相同配置、资源、`--steps` 总步数和输出目录，增加 `--resume .../checkpoint.last.pt`；保存优化器、调度器、步数和随机状态。恢复时 DataLoader 从新的采样循环开始，故不承诺与不中断训练逐位一致。最终 `checkpoint.pt` 含教师统计、三网络权重、校准量、配置和 manifest 摘要，只有该文件可用于推理。

新图推理（同相机/分辨率/编带位置）：

```bash
python run.py predict --manifest runs/data1/manifest.json \
  --checkpoint runs/d1_s/checkpoint.pt --image /path/to/new_image.png \
  --device cpu --output runs/new_prediction
```

预测保存 ROI 坐标、分数、OK/NG、ROI 异常图和叠加图。预测新图不需要原训练图仍在磁盘上，但需保留原 manifest。推理阈值固定于训练后的校准结果。

## 仓库与服务器同步

代码仓库：[1nkmark/EfficientAD](https://github.com/1nkmark/EfficientAD)。数据、权重、生成清单、预览和输出都被 `.gitignore` 排除。现有 DINOv3 代码与结果位于仓库外，原样保留。

```powershell
./scripts/sync_server.ps1 -Destination user@server -Port 22
# 已配置 SSH 别名时保留其端口和 IdentityFile：
./scripts/sync_server.ps1 -Destination gpu
```

遵循工作目录的 `jch_Server_Usage_Guide.md`，所有服务器项目写入均在 `/data/jch`。脚本只同步 `/data/jch/projects/efficientad_braid`：首次 clone，已有仓库只允许正确 origin、main、干净工作区下 fast-forward 更新。主机名、SSH 端口和凭据不写入公开仓库。它不会创建 Python 环境、安装依赖或启动实验。

详细后续顺序见 [服务器下一阶段](docs/server-next-steps.md)，验证记录见 [validation.md](docs/validation.md)。

## 测试

CI 使用 Python 3.12 + PyTorch 2.6 CPU；除纯数据单元测试外，验证 S/M 形状、冻结教师梯度、优化器更新，以及使用固定 S 教师的短训练→校准→checkpoint→测试流程。该流程只证明工程连通性，不代表编带准确率。没有 PyTorch 的本地环境会明确跳过模型测试。

```bash
python run.py download-weights --model-size small --weights-dir weights
EFFICIENTAD_TEST_WEIGHTS=weights python -m unittest discover -s tests -v
```
