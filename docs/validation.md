# 验证记录

日期：2026-12-03。代码配置阶段，不代表实际编带训练或部署性能。

- 本地 Python 3.12、NumPy 2.3.5、Pillow 13.0.0；没有安装 PyTorch。
- 修订后纯数据/指标测试 9 项通过，包括辅助数据隔离回归测试。PyTorch 集成测试 3 项在本地环境明确跳过，完整结果以 CI 为准。
- 四个 S/M 配置解析检查通过；Python 编译检查通过。
- 真实样本：dataset1 50 normal + 32 anomaly；dataset2 100 normal + 26 anomaly；准备阶段像素重复检查通过。
- dataset1：ROI `[0,400,2048,1605]`，正常 train/calibration/test=`35/7/8`，32 张异常 test，15 tiles/image。
- dataset2：ROI `[0,604,2048,1461]`，正常 train/calibration/test=`70/15/15`，26 张异常 test，10 tiles/image。
- 已检查两组训练正常图 ROI 预览，两条编带均在范围内。ROI 来自训练集；这不等于全部测试缺陷均在 ROI 内的保证。
- manifest 摘要：dataset1 `86cb3b45e295e1aba35ed7916d22b31124d21c4feab87f2d90d5ce16d9e2593c`；dataset2 `58a1b384593cd0035b0ba2d04de1b29b6c10b4b68c0bd70c07e50c7bf777dae1`。
- 初版 CPU 集成 CI：commit `144a0d9` 的 [11 项测试全部通过](https://github.com/1nkmark/EfficientAD/actions/runs/47062573260)，无跳过，包括 S/M 输出维度和冻结教师梯度、优化器更新；固定 S 教师短训练→校准→checkpoint→评估→一致性拒绝。修订后还验证辅助数据重叠拒绝、同数量辅助文件替换后的续训拒绝、空分组映射拒绝；最终状态请查看对应 commit 的 Actions。
- 尚未运行服务器 CUDA 训练、70,000 步正式实验、编带准确率评估或真实速度测试。

限制：当前划分按连续文件名近似采集顺序，不是独立批次验证。辅助 penalty 数据未在本地下载；教师权重由显式命令获取。公开仓库不包含原始图片、训练结果或生成清单。

独立审查未发现 Critical 问题，三项 Important 已补齐数据校验。两项 Minor 留待数据规模扩大时处理：校准当前保留所有正常校准图的 ST/AE 回拼图（当前 dataset2 约 201 MiB，大规模高分辨率数据需改为流式）；小 ROI 边缘映射已有常量图测试，尚无非均匀梯度图专项回归测试。CUDA 行为、正式收敛、实际准确率和延迟均待服务器阶段验证。
