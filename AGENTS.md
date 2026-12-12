# HSRL 工作约定

开工先读[错题本](docs/MISTAKES.md)、[当前状态](docs/CURRENT.md)和[研发入口](docs/HSRL.md)。当前训练或评测以 [候选登记](deploy/37.2.2-direct-v1.json)、Slurm 和实际落盘回执三方核对。历史报告中的排队安排、默认模型和启动命令只适用当时。

## 日常协作

- 两端只维护 `main`，GitHub `origin/main` 交换公开代码。每项修改只在一端编辑。NUS 负责模拟、研究和训练，Windows 负责实机、轻量测试和日志复核。开工查 `git status -sb`、`git fetch origin`、`git rev-parse HEAD origin/main`。干净且落后才 `git pull --ff-only`。分叉先保存并核对差异，禁止强推或覆盖他人改动。交接前核查公开内容，推送后另一端快进并核对提交。
- Windows 连接按 [NUS 手册](docs/NUS.md#连接)先探测，再按需后台恢复，勿暴露凭据。NUS 登录节点只做编辑、Git、提交和短查询。构建、测试、模拟与训练用 Slurm。查状态用 squeue、sacct 和日志，控制器 arm、advance 有提交副作用。
- [项目目录](docs/PROJECT_LAYOUT.md)区分源码和资产。冻结源码、旧工作树、wheel、权重、面板、原始日志和运行目录保持原位，禁止批量清理。公开提交不得包含原始对局、模型、本机配置、凭据或私有绝对路径。
- 当前重大机制、观测、动作、训练方式变更及新训练须先经用户审核。审核状态看 [CURRENT](docs/CURRENT.md)，旧任务授权不延续。同步维护状态、登记与验收证据。

## 实验与交付

1. 提交训练或评测前逐项跑[自检清单](docs/MISTAKES.md#提交训练评测前的自检清单)。新建独立目录，固定源码、工作树差异、引擎、规则、卡表、依赖和种子。实测 build_info、build_is_current 和合法动作。旧训练需按原始运行目录复现。历史合同不能通过修改哈希强行复用。
2. 从完整断点恢复模型、优化器、随机状态和下一局种子，核对 continuation、start、父摘要及首轮 KL。当前十抽五要显式指定 size=10。seven 表示七名对手。正式用 gpu 短队列单张 gpu:h100-96:1，排除 xgpi0，三小时墙钟，v3-throughput。先冒烟，再查作业号、首轮和吞吐。
3. 训练、选择和终验按完整局切分。核对 train 与 holdout 来源及合成模板，留出新种子，同场同座配对。每次新模型评测交付八名分布与最终阵容，按攻略核心、项目补充、未成型依次归类，见[评测规范](docs/WORKFLOW.md#终局阵容评测规范)。报告实际样本数与不确定性，区分诊断、晋级和实机收益。实机以客户端回执为准。
