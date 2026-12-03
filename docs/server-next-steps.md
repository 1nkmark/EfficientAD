# 服务器下一阶段

更新：当前完整操作入口见 [phase0-experiment-commands.md](phase0-experiment-commands.md)，详细环境核验记录保存在本地和服务器的 `.local/`，不进入 Git。本页保留原始配置顺序，不代表实验已运行。

本阶段只准备并同步代码，以下操作须在后续服务器环境配置阶段执行。遵循本地工作目录的 `jch_Server_Usage_Guide.md`：所有个人代码、环境、数据、权重、缓存、临时文件和结果仅在 `/data/jch` 下创建修改；不改系统、home 配置或 Conda base，环境变量只对当前命令或会话生效。

1. 确认 `/data/jch/projects/efficientad_braid` 的 commit 与 GitHub main 一致。
2. 只读检查 Python、驱动、GPU 占用、磁盘空间和已存在的编带原始数据路径。
3. 在 `/data/jch/envs/efficientad` 建独立环境，按驱动选择 PyTorch wheel；使用 Python 3.12。先安装数据依赖与 PyTorch，确认 `torch.cuda.is_available()`；不修改 Conda base、旧 AnomalyDINO 或共享环境。
4. 缓存/临时目录用 `/data/jch/cache`、`/data/jch/tmp`；权重用 `/data/jch/models/efficientad`；训练输出用 `/data/jch/outputs/efficientad`。
5. 用显式 `download-weights` 获取 S/M 教师；自动校验固定上游版本。确认辅助 penalty 数据来源/路径；如暂时缺失，先显式跑 no-penalty 消融，不将它当作完整复现。
6. 将本地 manifest 放到 `/data/jch/datasets/braid_defect/efficientad/data1/` 和 `data2/`（它们不进公开仓库），或在服务器用同样原始文件重新 `prepare`。通过 SHA-256 和 ROI 预览核对数据；设置 `--data-root` 指向包含两组原始子目录的位置。
7. 执行完整 `check`，确认权重/清单/数据/辅助图一致，运行 CPU/GPU smoke 和小步数训练。先核对两条编带都包含在 ROI 中；必要时使用新的数据配置重建 manifest。
8. 选定空闲 GPU，依次跑 dataset1 S、dataset2 S；再跑 M 对照。完整训练各用新目录，70,000 steps；不使用测试指标选择 checkpoint。
9. 导出独立测试集指标、漏检/误报和热力图；原图级预热50、统计500帧，报告均值/p95。
10. 记录 `pip freeze`、GPU/驱动、commit、配置、manifest 摘要、教师 SHA-256、辅助数据来源、种子和实际训练步数。以新划分重新运行 DINOv3 才能公平对比；旧结果只作历史参考。

小样本、连续采集帧和格式/光照差异仍是实验限制。该项目当前没有生产相机、PLC 或 TensorRT 部署集成。
