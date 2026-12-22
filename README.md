# HSRL 酒馆战棋 AI 研究

**2026 年 12 月 22 日暂停研发。** [暂停交接与恢复入口](docs/PAUSE.md) · [最新结论](docs/reports/37.2.2-growth22.md) · [逐模型成绩](docs/reports/37.2.2-growth22-tables.md)

HSRL 研究酒馆战棋策略能否在不同五族大厅里稳定争冠、减少尾部名次。Rust 模拟器支持完整八人局、合法动作、对局快照和分叉。Python 实体模型从教师整局做行为克隆，再通过自然 PPO 和终局名次学习。七席战团库提供按真人回合压力校准的对手。Windows 客户端把可见局面映射为模型输入，保存实际提交与游戏回执。模拟器源自 [AutoTavern](https://github.com/MCG-NJU/AutoTavern)。

**37.2.2 研究逐步决策质量与完整对局收益。** [自主研发与交接](docs/AUTONOMY.md) · [当前状态](docs/CURRENT.md) · [直接互打分级](docs/reports/37.2.2-direct-v1.md) · [历史研究](docs/reports/37.2.2-review.md)

| 目的 | 入口 |
| --- | --- |
| 接手工作、查作业和断点 | [当前状态](docs/CURRENT.md) · [工作约定](AGENTS.md) · [机器可读登记](deploy/37.2.2-direct-v1.json) |
| 从规则追到模型 | [研发入口](docs/HSRL.md) · [项目目录](docs/PROJECT_LAYOUT.md) · [战团库](docs/WARBAND.md) |
| 复查训练与评测 | [研究手册](docs/WORKFLOW.md) · [换版经验](docs/reports/37.2.1-training-lessons.md) · [历次报告](docs/reports/) |
| 双端协作 | [NUS](docs/NUS.md) · [Windows](desktop/README.md) |

两个工作区均跟踪 GitHub main。冻结实验分别保留源码、环境和数据，复现需按原回执选择。研究模型的模拟成绩不能直接换算为天梯分数。

## 快速运行模拟器

需要 Python 3.10+ 和 [rustup](https://rustup.rs)。Rust 版本锁在 [rust-toolchain.toml](rust-toolchain.toml)。NUS 上通过 [构建与验收入口](docs/NUS.md) 在计算节点编译。

```bash
git clone https://github.com/kk03kk/HSRL.git
cd HSRL
python -m pip install .
```

```python
import taverngym

assert taverngym.server_rules_version() == "37.2.2-hsrl"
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
