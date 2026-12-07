# HSRL 酒馆战棋 AI 研究

HSRL 研究酒馆战棋策略能否在不同五族大厅里稳定争冠、减少尾部名次。Rust 模拟器支持完整八人局、合法动作、对局快照和分叉。Python 实体模型从教师整局做行为克隆，再通过自然 PPO 和终局名次学习。七席战团库提供按真人回合压力校准的对手。Windows 客户端把可见局面映射为模型输入，保存实际提交与游戏回执。模拟器源自 [AutoTavern](https://github.com/MCG-NJU/AutoTavern)。

**当前综合参照和 Windows 默认模型为 Research-13030。** 它在新种子同场 3000 局中比 12005 提高 0.02647 Score。后续首段已至 14015，配对增益 +0.00537，95% 区间跨零；后续窗口已按原计划提交。[当前状态与接手步骤](docs/CURRENT.md) · [全项目审计](docs/reports/37.2-global-audit-20261207.md) · [真实棋力研究路线](docs/REAL_PLAY_ROADMAP.md)

V3.0 冻结模拟场的基线为 8941。9835 探索分支留作保底对照，正式九小时主线依次接至 9962、10998、12005。V2.1 历史冠军为 6240。[V3.0 基线](docs/reports/37.2-v3-baseline.md) · [九小时复核](docs/reports/37.2-v3-nine-hour-results.md) · [H100 吞吐](docs/reports/37.2-v3-h100-efficiency.md)

训练规则为 37.2-hsrl，客户端构建为 37.2.0.258741。每局八席，十族抽五。原 V2.1 面板每招募回合最多 100 次操作。新开发引擎使用 150 次操作、一次冻结按键和只购买的时空酒馆。[动作规则与观测](docs/PATCH_37.2_HSRL.md#招募动作合同)。V2.1 原生指纹为 `5976fa5d66d28685`，每次决策读取 4,131 个浮点数、130 个牌槽及 335 位合法动作掩码。Windows 实机控制台默认使用 V3.0 的 Research-13030 纯主模型，也可选择第 6984/7729 轮参数中点，可选 `V2.1-8455-Corrections` 实测跨代纠错后的纯主模型，或选 `V2.1-M6984-7729-Order1` 验证中点的圣洁庇护顺序。研究中新增了按真人实遇对手攻血与圣盾、毒分布校准的对照场。[乔治与圣洁庇护的独立验收](docs/reports/37.2-george-sanctify-8455.md) · [模型登记](deploy/37.2-v2.1.json) · [纠错续训与自然对局](docs/reports/37.2-systematic-correction.md) · [招募顺序专项教学](docs/reports/37.2-recruit-order-ppo.md) · [桌面手册](desktop/README.md)

历史 V2.1 三段 PPO 共完成 567,296 局，约 1.565 亿次有效更新决策。下表使用第三段同一留出面板的 2,016 个完整大厅种子，均采用纯主模型贪心推理。HSRL Score 按第一至第八名分别计 1、0.5、0、−0.1、−0.2、−0.4、−0.7、−1，再取整局平均。第 6240 轮在预登记的第一面板通过晋级。后两个端点保留作研究。当前证据衡量模拟场内棋力，天梯净上分仍需独立实机数据。[九小时训练回执](docs/reports/37.2-v21-9h.md) · [四断点研究与系统审计](docs/reports/37.2-v21-system-audit.md)

| 轮次 | 5513 起点 | 6240 第一段 | 6984 第二段 | 7729 第三段 |
| --- | ---: | ---: | ---: | ---: |
| 同场 HSRL Score | 0.11389 | 0.16716 | 0.19782 | 0.17465 |
| 冠军局数 | 313 | 397 | 471 | 462 |

另在 2,016 个新种子上，6984 与 7729 的等权参数中点得分 **0.20833**，正式冠军 6240 为 **0.12862**，同局差值的 95% 区间为 **[+0.04617, +0.11353]**。该候选已导出并通过跨平台动作复核。相对最新断点 7729 的优势仍待复验。随后从完整 7729 完成一次 90 分钟续训。新中点 7729/8099 在独立面板得 0.19831，6240 为 0.15585，7729 为 0.16047，当时 Windows 使用的旧中点为 0.20694。新中点通过相对 6240 的资格门槛。[90 分钟续训及独立评测](docs/reports/37.2-v21-7729-90m.md) · [实机发现的法术时机问题](docs/reports/37.2-v21-spell-timing.md)

| 要做什么 | 从哪里开始 |
| --- | --- |
| 回顾整轮如何完成，准备接入新补丁 | [研究流程与迁移手册](docs/WORKFLOW.md) |
| 找到引擎、教师、Python 模型、作业和产物 | [项目目录](docs/PROJECT_LAYOUT.md) |
| 查环境和 Slurm 操作 | [NUS 工作手册](docs/NUS.md) |
| 查看训练、分叉研究和实机问题 | [研发入口](docs/HSRL.md)、[四断点审计](docs/reports/37.2-v21-system-audit.md)、[实机逐局记录](docs/reports/37.2-desktop-acceptance.md) |
| 查脚本参数、门槛或基准接口 | [文档索引](docs/README.md) |

## 快速运行模拟器

需要 Python 3.10+ 和 [rustup](https://rustup.rs)。Rust 版本锁在 [rust-toolchain.toml](rust-toolchain.toml)。NUS 上通过 [构建与验收入口](docs/NUS.md) 在计算节点编译。

```bash
git clone https://github.com/kk03kk/HSRL.git
cd HSRL
python -m pip install .
```

```python
import taverngym

assert taverngym.server_rules_version() == "37.2-hsrl"
game = taverngym.Game(seed=1, config_json=taverngym.hsrl_config_json())
while not game.is_over():
    for seat in range(game.num_players):
        if game.needs_action(seat):
            game.step(seat, game.bot_action(seat))

print(list(game.placements()))
```

Windows 可从 [HSRL-Play.cmd](desktop/HSRL-Play.cmd) 启动模拟练习场。已经安装私有推理包的研究工作站用 `HSRL-Live.cmd --check` 核对部署，再从 [HSRL-Live.cmd](HSRL-Live.cmd) 打开控制台。NUS 的研究产物在 `~/projects/HSRL/artifacts/`。重放某次训练需具备登记的 wheel、训练池、权重及冻结配方。接手项目从 [AGENTS.md](AGENTS.md) 开始。

## 上游与许可

上游模拟器与论文基准的使用说明、引用和历史版本见 [中文说明](docs/upstream/README.zh-CN.md) 和 [English reference](docs/upstream/README.en.md)。代码采用 [MIT 许可证](LICENSE)，第三方游戏内容权利见 [NOTICE](NOTICE)。GitHub 发布源码和可公开的说明，权重、原始回放与完整训练产物保存在独立实验目录。
