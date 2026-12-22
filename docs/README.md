# HSRL 文档索引

**项目已暂停。** 请先读[暂停交接与资产索引](PAUSE.md)。早期报告中的启动命令和排期仅供复现。

首次接手先看[当前状态](CURRENT.md)、[自主研发手册](AUTONOMY.md)和[候选登记](../deploy/37.2.2-direct-v1.json)。技术细节见 [HSRL 研发入口](HSRL.md)、[研究流程](WORKFLOW.md)和[项目目录](PROJECT_LAYOUT.md)。

[当前模型与续训交接](CURRENT.md) · [全项目审计](reports/37.2-global-audit-20261207.md) · [真实棋力研究路线](REAL_PLAY_ROADMAP.md)

## 历史实验与专题参考

| 文档 | 用途 |
| --- | --- |
| [V2.1 四断点系统审计](reports/37.2-v21-system-audit.md) | 九小时复验、决策分叉、已封存的权重中点和下一轮训练准备 |
| [V2.1 单段 90 分钟续训](reports/37.2-v21-7729-90m.md) | 开发提名、独立配对区间与历史错误复测 |
| [V2.1 法术时机](reports/37.2-v21-spell-timing.md) | 范达尔实机、自然轨迹、经济与群体增益反事实 |
| [V2.1 实机技能与目标选择](reports/37.2-v21-live-targets.md) | 指向技能的提交与结算、第三回合资源账、复生目标的同局面断点对比与战斗分叉 |
| [正式 37.2 交付回执](reports/37.2-launch-qualification.md) | 当前规则与引擎、可续训断点、独立棋力和真实客户端验收 |
| [研究流程与迁移手册](WORKFLOW.md) | 阶段输入、产物、晋级条件、踩坑和下一补丁迁移 |
| [37.2 工程整理报告](reports/37.2-project-organization.md) | Windows、NUS、存储、连接与归档回执 |
| [37.2 技术审计和下一阶段路线](reports/37.2-engineering-audit.md) | 现役冻结链、引擎对照、观测、训练、评测和正式服准入 |
| [37.2 观测逐卡审计](reports/37.2-observation-audit.md) | 观测合同、单变量对照、证据和逐卡索引 |
| [项目目录](PROJECT_LAYOUT.md) | 根目录职责、源代码入口、生成产物和运行约定 |
| [NUS 操作手册](NUS.md) | Windows 隧道自愈、登录、冻结检出、构建和 Slurm 作业 |
| [37.2 模拟器](PATCH_37.2_HSRL.md) | 现役规则、动作与观测、训练采样验收 |
| [37.0.3 模拟器基线](SIMULATOR.md) | 历史实机回执与冻结版本 |
| [策略教师](STRATEGY.md) | 33 套攻略覆盖、站位策略、种子和代表对局 |
| [第 15 赛季流派攻略](battlegrounds_strategy_guide_s15.md) · [第 14 赛季攻略](battlegrounds_strategy_guide.md) | 流派核心、运营、成型、过渡及历史策略教学 |
| [BC 与 PPO 准入](BC.md) | 自然示范、纠错、18M 模型、独立验收和冻结初始化 |
| [首轮 PPO](PPO.md) | 配方、整轮追溯、第 208 轮概率精度故障与恢复 |
| [PPO 硬件对照](PPO_HARDWARE.md) | 整卡、并发、采样、训练吞吐和同权重核对 |
| [战团库](WARBAND.md) | 库生成、压力分层、原局隔离、牌池及虚拟席处理 |
| [37.0.3 九小时训练运行手册](OVERNIGHT.md) | 旧控制器的提交、恢复、自动决策、报告和结果检查 |
| [37.0.3 研究记录](reports/37.0.3.md) | 主要结果、限制、训练曲线及实验证据位置 |
| [37.0.3 收尾报告](reports/37.0.3-closeout.md) | 九小时最终评测、晋级模型和战团库训练经验 |
| [PPO 288 轮独立验收详表](reports/37.0.3-ppo288.md) | 权重、配对区间、每回合战力、全流派与动作审计 |
| [仓库工作约定](../AGENTS.md) | 编辑、发布、作业、冻结资产与版本迁移约定 |

## 上游引擎与评测参考

| 文档 | 用途 |
| --- | --- |
| [中文入口](upstream/README.zh-CN.md) · [English entry](upstream/README.en.md) | 上游快速开始、TavernGym 和 TavernBench、原论文引用 |
| [TavernGym](TAVERNGYM.md) | Python／Rust 接口、动作、观测、配置和性能 |
| [引擎架构](ARCHITECTURE.md) | 游戏状态、招募与战斗、脚本调度 |
| [卡牌内容覆盖](CONTENT.md) | 可实现的随从、英雄、法术、饰品与其他内容 |
| [时间扭曲酒馆](TIMEWARP.md) | 条件入口和扩展规则 |
| [37.0.2 补丁记录](PATCH_37.0.2.md) | 历史客户端卡表变迁与覆盖 |
| [TavernBench](TAVERNBENCH.md) | 于 36.6.3 封存的上游任务、标签和评分方式 |

阶段报告记录实验当时的引擎指纹、种子与配置。跨阶段读取指标时以同一表格的对手、补丁和样本定义为准。
