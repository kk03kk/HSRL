# CPU 工作负载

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

## 下一轮实验

1. 固定源码版本、CPU、编译选项、线程亲和性、种子范围和重复次数。记录局数、未正常终止数及结果摘要。
2. 将两个阶段独立计时和计数，预热后报告中位数和离散程度。对整个命令采样会混入启动和两个阶段的开销。
3. 先测 cycles、instructions 和分支行为，再根据机器支持的事件分析缓存。把对局阶段和热点函数对应起来后，再决定是否建模预取或分支预测。

原始测量写入本机 `runs/cpu/`。目前尚无可发布的 CPU 微架构改进结论。
