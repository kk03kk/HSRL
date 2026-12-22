# HSRL

**面向强化学习游戏模拟负载的 CPU 微架构性能分析与优化**

[中文研究报告](architecture/REPORT.md)　[English overview](architecture/README.md)　[复现实验](architecture/REPRODUCE.md)　[C++ 架构模型](architecture/model.cpp)　[训练实验](docs/experiments.md)

HSRL 用 Rust 模拟八人酒馆战棋对局，通过 Python 接口训练和评估策略。为了研究 CPU 执行一次策略决策需要多少工作，项目固定策略、对手和随机种子，回放 **384 局、107,265 次有效决策**，逐步核对观测、合法动作和终局结果。

## 从程序热点到处理器行为

Linux perf 采样发现，时光酒馆在一次筛选中会针对多个候选技能重复枚举英雄、排序并去重。[优化后的筛选逻辑](crates/taverngym/src/content/timewarp.rs)按原始顺序索引静态卡牌，只在当前筛选中复用技能池。两组负载各比较 12 对批次，每批 16 局。

| Xeon E5-2620 v3 单核对照 | 原始对手组 | 混合对手组 |
| --- | ---: | ---: |
| [Python 环境回放吞吐增益](architecture/results/bridge.csv) | **+20.13%** | **+13.83%** |
| [每决策退休指令](architecture/results/counters.csv) | 227,302 → 187,824 | 387,356 → 346,201 |
| [每决策 CPU 周期](architecture/results/counters.csv) | 158,748 → 128,839 | 249,216 → 219,124 |

吞吐量只计环境观测和状态推进，不含策略推理与训练更新。硬件计数覆盖整个回放进程。下图上排为实机计时，下排为两个各 300 万条指令的轨迹窗口模拟。

![CPU 回放吞吐、多核扩展、缓存容量与分支预测对照](architecture/results/overview.png)

- **缓存与分支预测**　[C++17 模型](architecture/model.cpp)读取 Valgrind Lackey 轨迹，比较缓存容量、相联度、LRU 与 FIFO，以及双位计数器和 gshare 的预测效果。
- **多核扩展**　固定 96 局离线回放，四进程各绑定一个物理核，相对单进程单线程达到 [3.29 倍和 3.33 倍加速](architecture/results/shards.csv)，计入启动和校验时间。
- **强化学习**　[实体 Transformer](python/taverngym/entity_policy.py)先从教师轨迹学习，再用 [PPO](python/taverngym/ppo_train.py) 更新。在 H100 NVL 同卡短测中，将完整微批次的前向、损失计算和反向传播录入 CUDA Graph，采样与更新合计吞吐从 [4,708 提升至 5,314 决策/秒](docs/experiments.md)。

## 快速验证

安装 Rust 工具链后，在仓库根目录运行以下命令。内置教师策略可以替代私有轨迹，验证回放和差分测试流程，无需模型权重或 GPU。

```sh
cargo test --locked --release -p taverngym --test cpu_rollout
cargo run --locked --release -p taverngym --example bench -- 100
```

[回放与 C++ 模型示例](architecture/README.md)　[基准测量方法](benchmarks/README.md)　[模拟器与接口](docs/architecture.md)　[构建与测试](docs/development.md)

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
