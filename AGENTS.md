# HSRL 工作约定

先读 [项目说明](README.md)、[构建说明](docs/development.md)和相关模块文档。开始前检查两端 git status -sb、git fetch origin、git rev-parse HEAD origin/main。只在一端编辑同一文件，通过 main 同步，干净且落后时仅快进。保护未提交工作和冻结检出，禁止强推。

## 两端职责

Windows 负责开发、轻量测试、桌面端和回放。已有工作站从项目根运行 powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/nus/tunnel.ps1 -Probe，连接不可用时按本地交接手册恢复。连接脚本与主机别名属于私有配置。NUS 项目位于 ~/projects/HSRL，登录节点只做编辑、Git 和短查询。构建、测试、模拟、性能采样和训练使用 Slurm 计算节点。

## 研究状态

CPU 基准与架构研究可单独开展。原强化学习训练、批量评测、实机和自动调度保持暂停。不得自行移除 runs/autonomy/PAUSE、启动旧控制器、部署或发送实机操作。两个工作区的 runs/maintenance/layout-af9a2cf/snapshot/docs/ 保留 PAUSE.md、MISTAKES.md、NUS.md、WORKFLOW.md、CURRENT.md 和原始报告。恢复旧实验前阅读这些记录并核对用户授权、登记、Slurm 状态与实际回执。旧排期不自动续接。

每次正式实验用新目录，固定源码、配置、依赖、卡表、种子与工作树差异，核对引擎指纹、结果一致性和独立评测。冻结源码、旧工作树、wheel、权重、模型包、原始对局和日志保持原位。公开仓库只提交可公开的源码、说明与去标识的汇总。
