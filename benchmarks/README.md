# CPU 工作负载

测量单线程整局性能请先看[阶段一 · 整局基线](../architecture/profiling/README.md)。新入口会拒绝提前终止的局，并核对重复运行的结果。

## 整局与战斗快速试跑

[基准程序](../crates/taverngym/examples/bench.rs)在一个进程中依次执行两项单线程测试。只需 Rust 工具链，参数为正整数。

```sh
cargo build --locked --release -p taverngym --example bench
cargo run --locked --release -p taverngym --example bench -- 100
```

| 输出 | 输入和计时范围 | 解释 |
| --- | --- | --- |
| full games | 默认规则，从种子 0 开始连续跑指定局数，包含内置策略 | 比较完整模拟吞吐。决胜战斗计数来自各座位统计，双方可能分别计数。 |
| combats | 取种子 0 的终局保存棋盘，在同一个游戏对象上轮换对阵 20,000 次 | 观察重复战斗开销。随机状态继续推进，棋盘样本有限。 |

[内置策略](../crates/taverngym/src/bot.rs)与 [HSRL 训练配置](../crates/taverngym/src/config.rs)有不同的执行路径。当前基准不含 PyTorch 推理、GPU 更新或实机采集。

## 强化学习环境回放

[回放入口](rollout.rs)按已记录的决策推进 Arena，分开统计观测编码和环境推进。[研究报告](../architecture/REPORT.md)给出真实策略、硬件计数器和模型结果。[公开示例](../architecture/README.md)使用脚本教师，无需模型权重。
