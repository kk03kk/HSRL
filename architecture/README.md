# CPU microarchitecture study for reinforcement learning game simulation

How much CPU work does it take to produce one policy decision? This study records complete actions from a frozen PPO policy, replays them against the Rust environment and measures the cost of observation and state transitions. Separate experiments cover the Python binding, full scripted games and worker scaling.

[中文研究报告](REPORT.md) · [Reproduction guide](REPRODUCE.md) · [原始基准设计](profiling/README.md) · [Study notes](STUDY.md)

![Throughput gain, scaling, cache capacity and branch history](results/overview.png)

## Main result

A cycle profile exposed repeated construction of the set of available hero powers during a single Timewarp visit. The [optimized filter](../crates/taverngym/src/content/timewarp.rs) indexes immutable card metadata in database order and lazily computes lobby membership once per visit. The two opponent settings use disjoint seeds.

| Xeon E5-2620 v3, one CPU | Original | Mixed |
|---|---:|---:|
| Games | 192 | 192 |
| Policy decisions with multiple legal actions | 54,721 | 52,544 |
| Median paired Rust replay throughput gain | +25.12% | +15.14% |
| Instructions per decision, process scope | 227,302 → 187,824 | 387,356 → 346,201 |
| Cycles per decision, process scope | 158,748 → 128,839 | 249,216 → 219,124 |

At the Python binding, the same index improved environment throughput by [20.13% and 13.83%](results/bridge.csv). Running four independent replay processes on four physical cores gave [3.29× and 3.33× speedups](results/shards.csv) over one process, including startup and validation.

Each timing comparison uses 12 disjoint 16-game batches per setting. Both builds use packed observations and a dedicated simulation worker. Timers cover the two environment calls. PMU runs include startup and validation. Policy inference, action selection, backpropagation and live gameplay are outside the timed region.

## Try it without weights

From the repository root, use a fresh output directory and a UTF-8 shell. The built-in teacher supplies a reproducible proxy for the private PPO traces.

```sh
cargo test --locked --release -p taverngym --test cpu_rollout
cargo build --locked --release -p taverngym --example rollout
mkdir -p runs/cpu/demo
bin=target/release/examples/rollout
"$bin" original 141000000 8 1 teacher > runs/cpu/demo/games.jsonl
"$bin" runs/cpu/demo/games.jsonl 0 8 1 time
c++ -std=c++17 -O2 architecture/model.cpp -o runs/cpu/demo/model
runs/cpu/demo/model
```

## Read the evidence

- [Replay harness](../benchmarks/rollout.rs) checks complete terminal rows. Verification mode also hashes active slots, feature bits, card IDs and legal masks at every step.
- [Paired timings](results/paired.csv) and [summary](results/timings.csv) separate inventory reuse, contiguous observation storage, worker lifetime and the Timewarp index.
- [Hardware counts](results/counters.csv) contain raw totals and normalized metrics. [Scaling](results/scaling.csv) covers four physical cores with two logical CPUs per core.
- [C++ simulator](model.cpp) replays application conditional branches and virtual data addresses. [Original](results/model1.csv) and [Mixed](results/model2.csv) each represent one early execution window. They characterize sensitivity to design parameters. They do not estimate the speed of a commercial CPU.

Weights, game histories, address traces and cluster configuration are excluded.
