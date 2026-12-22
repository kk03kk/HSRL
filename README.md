# HSRL

**酒馆战棋模拟、强化学习与处理器性能研究** · [CPU research in English](architecture/README.md)

在同一个对局状态上尝试不同决策，可以检验策略是否真的改善了终局名次。固定对局种子、模型参数和更新顺序，还可以检验一次系统优化究竟节省了多少计算时间。HSRL 用同一套八人对局模拟环境研究这两个问题。

[模拟器与接口](docs/architecture.md) · [训练与实验结果](docs/experiments.md) · [CPU 基准](benchmarks/README.md) · [构建与测试](docs/development.md)

## 研究进展

| 方向 | 已有实现与结果 |
| --- | --- |
| 游戏模拟 | Rust 引擎执行回合和战斗，支持合法动作、状态快照、分叉与批量采样。 |
| 策略学习 | 实体 Transformer 先从教师轨迹学习，再用 PPO 更新。用相同座位、种子和对手条件比较终局名次。 |
| 训练加速 | 在 H100 NVL 上将完整微批次前向、损失和反向录入 CUDA Graph。一次同卡对照中，采样与更新合计吞吐从 4,708 提升到 5,314 决策/秒，约 **+12.9%**。 |
| CPU 性能 | [冻结策略回放](architecture/REPORT.md)覆盖 384 局、107,265 次有效决策。Xeon 上两组 Python 环境调用吞吐提升 **13.8%～20.1%**，不含策略推理与训练更新。 |

## 从一局游戏开始

安装 Rust 和 Python 3.10+ 后，在仓库根目录运行 `python -m pip install .`。以下示例用内置策略完成一局，无需模型权重、GPU 或游戏客户端。

```python
import taverngym as tg

game = tg.Game(seed=1, config_json=tg.hsrl_config_json())
while not game.is_over():
    for seat in range(game.num_players):
        if game.needs_action(seat):
            game.step(seat, game.bot_action(seat))
print(list(game.placements()))
```

只测 CPU 可以跳过 Python 安装，直接运行以下命令。

```sh
cargo run --locked --release -p taverngym --example bench -- 100
```

## 代码地图

| 目录 | 适合从这里开始 |
| --- | --- |
| [crates](crates/) | Rust 模拟器、内置策略、测试与 PyO3 绑定 |
| [python](python/taverngym/) | Python 环境、实体模型、行为克隆与 PPO |
| [architecture](architecture/) | 硬件计数器、C++ 缓存与分支预测模型、实验数据和复现步骤 |
| [benchmarks](benchmarks/) | CPU 工作负载、测量方法与结果边界 |
| [tools](tools/) | 训练实验、性能对照、对局评测与数据处理 |
| [tests](tests/) | Python 接口、训练与桌面模块回归测试 |
| [desktop](desktop/) | Windows 练习场和可选的本地模型客户端 |
| [deploy](deploy/) | Slurm 作业模板与版本化实验配置 |
| [docs](docs/) | 系统设计、实验记录与复现说明 |

公开仓库包含源码与实验摘要。训练池、原始对局、模型权重和本机配置单独保存。模拟结果只适用于对应的规则和对手分布。

[MIT 许可](LICENSE) · [代码来源与第三方内容](docs/NOTICE.md)
