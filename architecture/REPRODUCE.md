# 复现实验

[研究报告](REPORT.md) · [英文入口及无需权重的示例](README.md)

## 构建与数据

实验采用 Rust 1.98.1、Cargo.lock、默认 season15 卡表和 release 配置。Windows 11 使用 Ryzen 9 8940HX，计时绑定逻辑处理器 4。Linux 使用 Slurm 分配的 Intel Xeon E5-2620 v3，进程固定在分配集合内，频率未锁。每次创建独立目录，保留版本号、依赖、输入摘要和节点配置。正式测量在计算节点执行。

| 代号 | 引擎版本 | 用途 |
|---|---|---|
| A | 2cf118c | 普通补货前 |
| B | d1b5400 | 库存总数复用 |
| C | 9c1a1a5 | 连续观测、可复用工作线程及对照开关 |
| D | 577d3bc | 时光酒馆索引 |

主对照用 C 和 D。分别在干净工作树编译，保持两个二进制独立。以下命令从包含仓库的同一 shell 运行，历史版本需要对应 Git 对象。

```bash
set -eu
root=$PWD
lab=$(mktemp -d)
git worktree add --detach "$lab/src" 9c1a1a5
git worktree add --detach "$lab/opt" 577d3bc
for v in src opt; do
  (cd "$lab/$v" && cargo build --release --locked -p taverngym --example rollout)
done
cd "$lab"
a="$root/architecture"
c=src/target/release/examples/rollout
d=opt/target/release/examples/rollout
"$c" original 142000000 192 1 teacher > p1.jsonl
"$c" mixed 143000000 192 1 teacher > p2.jsonl
"$d" p1.jsonl 0 16 1 verify
```

公开命令生成教师代理轨迹，可验证方法，数值与报告不同。正式输入来自冻结权重。要重建正式输入，在包含兼容模型包及其 Python 扩展的环境中，用下列命令替换生成轨迹的两行。包与权重保留在私有环境，避免将模型或服务器配置提交到 Git。运行前确认输出文件不存在。

```bash
PYTHONPATH="$bundle/python" python "$a/freeze.py" "$bundle" Research-53146 p1.jsonl 142000000 192 original
PYTHONPATH="$bundle/python" python "$a/freeze.py" "$bundle" Research-53146 p2.jsonl 143000000 192 mixed
```

冻结引擎 6f6f0c7fbe9ea8aa，策略第 53146 轮，PyTorch 2.10.0+cu130，每批最多 48 局，贪心选取。权重、静态特征及元数据必须通过核对。文件换行符也影响文件摘要。二进制与输入指纹见 [manifest](results/manifest.json)。

## 计时、采样和硬件计数

```bash
python3 "$a/measure.py" "$c" linux p1.jsonl p2.jsonl --scale
python3 "$a/paired.py" "$c" "$d" contrast p1.jsonl p2.jsonl --perf
python3 "$a/shards.py" "$d" p1.jsonl p2.jsonl > shards.jsonl
bash "$a/profile.sh" "$c"
```

Linux 需要 perf 权限。共享批次实验使用 4 个物理核、每核 2 个硬件线程。shards 需要 taskset。只用单核时去掉 --scale 并跳过 shards。profile.sh 使用 GNU objdump、readelf、perf，向当前新目录输出文件。重复采样 D 时使用另一个目录，不能覆盖 C 的跳转表。perf 事件随硬件改变，检查权限、覆盖率和支持情况。报告采用 paired.py 的三组事件，丢弃 measure.py 初测中复用严重的缓存事件。

ROLLOUT 取 base、pack、reuse、both，分别对应两项都关闭、仅缓冲区直写、仅复用线程和两项都开。默认为 both。time 不计算逐步摘要，仍检查终局及动作数。verify 在时间窗口之外加入逐步哈希。这两种模式分别运行，不合并耗时。有效决策数取游戏引擎的 decisions 计数。

**Python 接口。** 在两个独立工作树内分别执行 cargo build --locked --release -p taverngym-py，将各自 target/release/lib_core.so 复制为对应临时工作树下 python/taverngym/_core.so。使用安装了 NumPy 的兼容 Python，保持部署目录不变。

```bash
python3 "$a/bridge.py" src/python opt/python p1.jsonl p2.jsonl > bridge.jsonl
VERIFY_ALL=1 python3 "$a/bridge.py" src/python opt/python p1.jsonl p2.jsonl > verify.jsonl
```

**历史回归。** A、B 早于回放程序。在临时检出中加入 C 的 benchmarks/rollout.rs 和示例注册。仅将 observe_batch(pack) 换成 observe()，step_batch(&actions, reuse) 换成 step(&actions)，删除未用的模式选择。固定同一编译器和卡表。Windows 用 paired.py 依次比较 A/B、C/D、B/D，输出目录 inventory_pair、contrast_win、final_win。用 measure.py 对 C 运行 --reference 指向 B，输出 win。整局对照使用 profiling/compare_games.py 对 B、D 构建的 full_games 运行 --cpu 4。不同轮次绝对值会随系统负载变化。

## C++17 模型与轨迹

```bash
c++ -O2 -std=c++17 "$a/model.cpp" -o model
./model
for i in 1 2; do
  python3 "$a/window.py" "$c" "p$i.jsonl" "winp$i.gz"
  gzip -dc "winp$i.gz" | ./model jumps.txt 0x108000 > "model$i.csv"
done
```

Valgrind 3.22 Lackey 的 PIE 基址必须与本次编译对应。脚本核对入口和 append_view 地址，边读边丢弃启动段，截取有限窗口后终止本次采集进程。模型按指令数停止，解压进程可能提前收到管道关闭信号。两个窗口分别以同一 ELF 和跳转表建模。模型内置顺序、跨行、冲突、重复、LRU/FIFO 区分、恒定方向、交替方向和相关分支断言。拒绝采样不足和方向异常的输入。对公开教师轨迹若过短，改选能覆盖完整窗口的种子并记录差异。

## 结果目录

集中保存上述命名的各组数据供 report.py 读取。该脚本面向本次双平台实验布局，依赖 win 作为逐步校验基准。单独试跑可直接读取 samples.jsonl。使用新的输出位置，避免覆盖已发表结果。

```bash
python3 "$a/report.py" . tables
python3 "$a/interfaces.py" . tables
```

[结果目录](results/)附有分批数据、硬件计数汇总和模型结果。plot.py 依赖 Matplotlib，按 results 内的 CSV 重绘 PNG 和 SVG。原始轨迹、机器地址、权重和计算节点日志不随报告分发。
