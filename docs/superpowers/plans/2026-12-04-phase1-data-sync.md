# 第 1 期数据同步与命令文档实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**目标：** 用当前本地最终标注的数据替换服务器第 1 期数据，并在代码仓库中发布完整的第 1 期 EfficientAD 命令文档。

**方案：** 原始第 1 期图片放在 `/data/jch/datasets/braid_defect/raw/phase1`，在 EfficientAD 数据目录下创建英文数据视图和不可变 manifest，使用支持第 1 期样品的启动器与配置。训练只使用正常的 `OK` 图片；所有 `NG` 和 `synthetic_NG` 图片只作为测试数据。

**技术栈：** Bash、PowerShell、Python/PyTorch、Git、`gpu` SSH 别名、SCP/远程 tar 流。

## 全局约束

- 遵守 `jch_Server_Usage_Guide.md`，服务器写入只允许在 `/data/jch` 内。
- 同步期间不启动训练、推理、测速或 GPU smoke 任务。
- 只替换服务器现有的第 1 期数据，不能影响第 0 期数据和已有输出。
- 第 1 期各样品分别建立 manifest，因为 Sample 1 是 2448×800，Samples 2–4 是 2448×1718。
- 使用 Sample 1 的最终标注，生成 manifest 前拒绝重复图片内容。

## 检查重点

- 替换服务器数据不能影响第 0 期数据或实验输出。
- 命令文档中的每条实验命令都必须以 `--gpu N` 结尾。
- 训练和校准不能读取异常图片。
- 四个第 1 期样品都要有明确路径、配置、manifest、smoke、正式训练、推理和测速命令。
- 报告完成前必须用文件数量和哈希核验同步结果。

### 任务 1：重新统计并核验本地第 1 期数据

- [ ] 统计每个样品的 `OK`、`NG`、`synthetic_NG` 文件数。
- [ ] 确认 Sample 1 没有重复内容或处理剩余冲突。
- [ ] 记录尺寸和最终数量，写入命令文档。

### 任务 2：替换服务器第 1 期数据

- [ ] 检查服务器现有第 1 期路径，确认位于 `/data/jch` 内。
- [ ] 只替换现有第 1 期数据视图，并上传本地最终数据。
- [ ] 核对服务器数量、尺寸和代表性 SHA-256 哈希。

### 任务 3：增加第 1 期配置和命令文档

- [ ] 按第 0 期命名方式增加四个样品的 small/medium 配置。
- [ ] 增加 `docs/phase1-experiment-commands.md`，覆盖所有样品的 preflight、smoke、训练、推理和测速命令。
- [ ] 说明只用 OK 训练、异常只进测试、全量测速和物理 GPU 编号规则。

### 任务 4：发布并核验

- [ ] 在不启动实验的情况下运行静态配置和命令检查。
- [ ] 提交第 1 期配置、命令文档和本计划。
- [ ] 推送 GitHub，并更新服务器代码检出。
- [ ] 核验本地、GitHub 和服务器的 commit 与文件状态，报告准确路径。

