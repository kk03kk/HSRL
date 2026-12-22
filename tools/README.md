# 实验工具

模型与环境实现位于 [Python 包](../python/taverngym/)。以下工具用于组织数据、调用训练程序和对照结果。单次启动一个脚本前请核对对应实验所需的输入。

| 工作 | 入口 |
| --- | --- |
| 行为克隆 | [数据准备](bc_prepare_data.py)、[预检](bc_preflight.py)、[训练契约](bc_contract.py) |
| PPO 性能 | [采样与更新基准](high_pressure/benchmark_headless_ppo.py)、[对照](high_pressure/compare_headless_benchmarks.py)、[硬件报告](ppo_hardware_report.py) |
| 对手与评测 | [对手库](high_pressure/direct_bank/)、[自然对局评测](high_pressure/direct_v2/)、[配对比较](hsrl_score/paired_lobby.py) |
| 回放与验收 | [离线回放](live_replay/)、[验收脚本](acceptance/) |
| 集群 | [作业辅助](nus/)、[Slurm 模板](../deploy/slurm/) |

按版本命名的脚本服务于冻结实验。部分程序依赖私有的轨迹与对手库。跨机器查询使用环境变量 `HSRL_NUS_HOST` 指定 SSH 别名，也可读取本地 `runs/nus-tunnel/host.txt`。
