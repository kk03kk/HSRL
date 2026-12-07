# HSRL 工作约定

接手先读[当前状态与操作顺序](docs/CURRENT.md)、[全项目审计](docs/reports/37.2-global-audit-20261207.md)与[真实棋力路线](docs/REAL_PLAY_ROADMAP.md)。13030 是当前综合参照，14015 是本轮首段端点，未通过相对 13030 的综合提升判据。
V3.0 九小时纯 PPO 已从 8941 接续至 9962、10998、12005。随后独立运行的三小时段已完成，13030 对 12005 在新种子同场 3000 局的 Score 提高 0.02647。查[本段结果](docs/reports/37.2-v3-12005-13030-results.md)、[完整断点与作业登记](deploy/37.2-v3-12005-next.json)及[九小时结果](docs/reports/37.2-v3-nine-hour-results.md)。从 13030 完整断点继续的三个三小时窗口已获授权并提交。作业号、依赖及各段 3000 局结果路径见[本轮续训登记](deploy/37.2-v3-13030-nine-hour.json)。

正式续训使用 `gpu` 短队列、`gpu:h100-96:1`、`v3-throughput` 和三小时墙钟，排除 xgpi0。在新的独立目录登记父断点、训练种子游标和评测面板，并在启动前核对 `continuation.sha256`、`start.sha256`。12005 跟进段以 `eval-inputs.sha256` 固定评测输入，本轮三段以根目录 `campaign.sha256` 固定评测代码、合同与种子。12005 段的 `training/latest.pt` 已是 13030 的完整断点，其起点摘要保留原 12005。段末摘要和配对结果见登记中的 `result`。[九小时原始登记](deploy/37.2-v3-nine-hour.json) · [单卡吞吐复测](docs/reports/37.2-v3-h100-efficiency.md)

## 接手时的第一轮核对

先读 [研发入口](docs/HSRL.md) 和 [V2.1 系统审计](docs/reports/37.2-v21-system-audit.md)。`deploy/37.2-active.json` 的 `simulation_release` 指向现役模拟登记。V3.0 对应 8941 完整断点、150 次招募操作和逐回合攻血压力场。训练用 train 库，3000 局固定面板使用 holdout 库；候选按冻结的 CPU BF16 合同配对。见 [V3.0 登记](deploy/37.2-v3.0.json) 及[规则、回执与复测命令](docs/reports/37.2-v3-baseline.md)。V2.1 登记的 `iteration` 是起点 5513，`campaign.best_iteration` 为冠军 6240，`latest_iteration` 为 7729。`campaign.endpoints` 给出原九小时四个断点。`followup_segments` 登记原九小时之后各次正式续训的完整断点、推理权重、提名方式及同场独立分差。登记中的 `artifacts/...` 相对于 NUS 项目根。正式运行目录中的 `v21.json`、面板、脚本及哈希清单保留提交作业时的原件。[V2.1 登记](deploy/37.2-v2.1.json)

在 Windows 项目根运行以下只读核对。探测失败时执行恢复命令，再次探测。SSH 别名、可信主机密钥和用户级 DPAPI 凭据由已配置的工作站提供。新机器的登记方式及故障日志位置见 [NUS 连接手册](docs/NUS.md#连接)。

```powershell
git status --short --branch
git rev-parse HEAD
git ls-remote --heads origin main
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/nus/tunnel.ps1 -Probe
# 仅在探测失败时执行
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/nus/tunnel.ps1
ssh hsai-nus 'cd ~/projects/HSRL && git status --short --branch && git rev-parse HEAD && git remote -v && squeue -u $USER'
```

## 常用入口和资产

从 8617 接续的十类纠错研究在 NUS 审计根的 `priority-search-s1/universal-8617-r1/`。先读 `acceptance_contract.json`、`freeze-contract.json` 和各段 `ppo-v*/resume-entry.json`，区分教学权重与完成 PPO 的端点。核对 `train-summary-*.json`、`confirm*-*-score.json`、`legacy-*.json`、`natural-evidence-*.json` 和 `challenge-*.json`。第一次点击冻结不计错。应从冻结后的真实合法动作开始比较，检查买牌后的跨回合收入、保留实体和刷新触发。Windows 的 `runs/research/37.2-universal-8617/` 保存离线验收及关键回执。[十类纠错与独立评测](docs/reports/37.2-8617-systematic-correction.md)

该研究已按用户要求在第二段 8941 暂停。NUS 的 `ppo-v2/training/latest.pt` 是可续训的完整断点，`ppo-v2/final-policy.pt` 是对应推理权重。8941 通过独立棋力非劣线，十类纠错和反例保持仍有缺口。核对 `second-stage-closeout.json`、`scheduler-stop-8941.json` 与 `resource-strata/summary-ppo-v2.json` 后可复查本次裁定。恢复训练需等用户解除本次暂停。

从完整 8267 接续的纠错段依次为审计根的 `priority-8267-ppo-01/`、`priority-joint-02-partition/`、`priority-resources-03-id/` 和 `priority-verified-04/`。每段的 `resume-entry.json` 可核对权重来源、优化器及种子游标，正式端点以 `endpoint.json` 为准。第三段实体编号修正见 `priority-search-s1/stage3/id-overlap-all.json`。第四段直接继承完整 8419，复习数据的规则、种子切分及摘要在 `priority-search-s1/verified-strict/data.json`，整局配对和可见顺序的迁移结果分别在 `stage4/research-results.json` 和 `stage4/strict-transfer.json`。

从完整 8455 接续的端点 8512 保存在审计根的 `priority-power-05/`。回放同级 `priority-search-s1/stage5/` 下的 `design.json`、`data.json`、`fit.json`、`power-final-acceptance.json`、`retention.json`、`research-results.json`、`mechanic-results.json` 和 `george-same-states.json`，分别核对分组、纠错样本、暖启动、三个原回合、反例、配对棋力及自然局迁移。正式续训保留 8512 优化器和种子游标。优先对照目标区位和冻结后漏买的新反例，所有独立验收种子继续留出。[8512 研究回执](docs/reports/37.2-george-sanctify-8455.md)

跨代纠错审计在 NUS 审计根的 `priority-search-s1/`。查历史策略逐动作证据读 `grade-*.json`，查实际出现频率读 `natural-result-*.json`。护甲高低成对复测、同种子整局分差及后续完整断点见[系统性纠错研究](docs/reports/37.2-systematic-correction.md)。其中同一张牌的使用方向和整局表现需要分别验收。

从完整 8099 恢复的正式研究在同一审计根的 `order-8099-s1/`。先读 `research-plan.json` 核对主要比较对象和原始面板，再依次读取 `nomination.json`、`independent-results.json`、`fixed-order-results.json` 和 `transfer-evidence.json`。同级 `order-8099-ops/` 保存冻结的提交与后处理脚本。专项教学回执在 `order-readout.json`，可选 Windows 中点的另两个面板在 `probes/windows-readout/`。Windows 离线复现、安装、回滚清单在 `runs/research/37.2-recruit-order-8099/receipts/`。运行 `python tools/hsrl_score/fit_shield_order.py --help` 可重用整局切分的拟合入口。[招募顺序研究及证据](docs/reports/37.2-recruit-order-ppo.md)

当前最值得接续的工作在 NUS 的 `artifacts/audits/37.2-v21-system-audit/`。其 `midpoint/receipt.json` 登记研究候选；`next-7729/research-plan.json` 登记已完成的 90 分钟训练与两个面板。读取同目录 `nomination.json`、`independent-results.json`、`decision-results.json` 和 `revisit-results.json` 核对提名、棋力和错误复测。实机法术时机资料位于审计目录下的 `windows-selection/spell-timing-verified/`。参见[追加段回执](docs/reports/37.2-v21-7729-90m.md)和[法术时机研究](docs/reports/37.2-v21-spell-timing.md)。追查此前发现的目标错误、失败教学实验和冻结教师见[审计回执](docs/reports/37.2-v21-system-audit.md)。

| 场景 | 文件或目录 | 使用方法 |
| --- | --- | --- |
| 模拟、观测、策略 | `crates/taverngym/src/`、`crates/taverngym-py/`、`python/taverngym/entity_policy.py` | 用发布 wheel 实测 `build_info()` 和 `build_is_current()`。构建提交相同仍可能有未提交源码，须同时核对指纹。 |
| 正式训练 | `deploy/slurm/headless_segment.sh`、`tools/high_pressure/train_v13.py` | 从完整断点恢复优化器、随机状态和下一局种子。按当前用户授权选择续训范围。在独立目录验证完整断点、采样游标、引擎及设备。历史段的路径和结论从登记读取。 |
| 段末评测 | `tools/high_pressure/evaluate_v13.py`、`tools/high_pressure/v21_campaign.py` | 晋级时锁定同场同座、留出池、轮子和推理包。历史控制器的 `arm` 与 `advance` 可提交训练，查结果直接读 `results.json`。 |
| 决策研究 | `tools/high_pressure/audit_v21_decisions.py`、`tools/hsrl_score/audit_target_choices.py` | 从独立开发种子收集自然动作、合法评分及快照。按整局留出，重放替代路线至同一回合末。保留原本正确的反向对照。 |
| 私有资产 | `artifacts/audits/`、`artifacts/releases/`、`artifacts/warband/` | 在 NUS 查冻结断点、库、作业日志、配方和源代码。旧仓库与 Windows 归档位于 `~/projects/HSRL-Archive/`，按 `catalog/` 的清单恢复。 |
| Windows | `runs/deployment/37.2-official/active.json`、[桌面手册](desktop/README.md) | 指针选择本机发布包，包内清单决定可选版本和默认模型。用离线重放或练习场先复验，实机动作以客户端回执为准。 |
| GitHub | `origin/main` | 在公开基线上构建普通快进发布提交。核查待推对象、私有绝对路径及文档链接。开发分支和冻结工作树的私有历史保存在研究端。 |

## 实验与协作规范

- 开始任务先读 [HSRL 研发入口](docs/HSRL.md) 和相关模块手册，核对当前检出、冻结运行及资产回执。规则、观测、模型或部署合同变化时，同步维护对应入口和验收记录。
- NUS 的 `~/projects/HSRL` 是日常开发与训练工作区。研究主线为 `codex/hsrl`，`origin` 指向用户的 HSRL GitHub 仓库，`upstream` 用于读取 AutoTavern。Windows 的 `D:\HSRL` 负责查看、轻量测试和实机验证。
- Windows 连接 NUS 时先探测 `hsai-nus`。断线使用 HSRL 的 [隧道自愈入口](tools/nus/tunnel.ps1)，按 [NUS 操作手册](docs/NUS.md#连接) 复用本机已登记的加密凭据。
- 登录节点用于编辑、Git、提交作业和短日志查询。编译、测试、批量模拟和训练用 Slurm 计算节点。具体入口见 [NUS 操作手册](docs/NUS.md)。
- 正式实验用独立输出目录、固定源码、已核对的原生 wheel。记录提交、引擎指纹、服务器规则、卡表、依赖、种子、作业号、模型和配方的摘要。运行中的冻结检出与已登记的历史产物分别保留。
- 策略、教师数据和模型共用 `RulesConfig::hsrl()` 或 `taverngym.hsrl_config_json()`。现役规则为 37.2-hsrl，八席十族抽五、禁主动换位和取消、每回合 150 次招募操作与一次冻结按键。时空酒馆只购买。原有独立评测仍用冻结 wheel 的 100 次规则。先过引擎验收，再生成训练数据或变更规则。来源与回归见 [37.2 模拟器验收](docs/PATCH_37.2_HSRL.md)。
- 整局为训练、开发和独立评测切分单位。配对核对种子、座位、大厅、动作合法性和自然终局。开发集用于选择，独立集用于晋级。指标和流程见 [研究手册](docs/WORKFLOW.md)。
- PPO 自主长训默认沿当前主线的有效断点连续推进，训练中检查运行和断点，棋力主要在段末评估。根据实质性停滞、退化或明确的工程问题决定调整。同起点等预算对照用于需要归因且会影响后续训练投入的决策。详见 [PPO 续训与配方调整](docs/WORKFLOW.md#ppo-续训与配方调整)。
- PPO 以不同大厅和对手条件下的整局棋力为目标。结合对局结果、各阶段运营和阵容成型验收。T12 战力等单点指标用于诊断，续训和晋级根据多项证据决定。
- HSAI 和旧 AutoTavern 提供证据及迁移来源。现役入口、明确依赖和采集配置都保存在 HSRL。按 [项目目录](docs/PROJECT_LAYOUT.md)寻找代码和产物。
- GitHub 发布前确认目标仓库和基线，检查提交树与文档链接。源码、说明和去标识化的轻量报告可跟随代码发布。原始日志、凭据、模型、数据和本机配置保存在项目的独立资产目录。
