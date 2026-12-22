# 从游戏状态到策略更新

```text
Rust Game ── 动作掩码与观测 ──▶ PyO3 ──▶ 批量环境 ──▶ 实体策略网络
   ▲                                                    │
   └────────── 选取合法动作并推进回合 ◀──────────────────┘
   │
   └── 终局名次与轨迹 ──▶ PPO 更新 ──▶ 断点 ──▶ 独立评测
```

## 模拟

[引擎](../crates/taverngym/src/lib.rs)维护八个座位、酒馆、卡池和随机状态。[动作模块](../crates/taverngym/src/actions.rs)根据当前座位计算合法动作。[战斗模块](../crates/taverngym/src/combat.rs)复制双方棋盘并处理战斗事件。研究分叉策略时需要同时保留随机状态，单独复制可见棋盘不足以重放完整游戏。

[规则选项](../crates/taverngym/src/config.rs)区分默认配置与 HSRL 研究配置。比较结果前应核对卡表、规则、策略和终止条件。历史机制可查阅 [Timewarp](TIMEWARP.md)。

## 学习

[PyO3 绑定](../crates/taverngym-py/src/)提供原生接口。[批量环境](../python/taverngym/batch.py)组织多局观测，[实体网络](../python/taverngym/entity_policy.py)对状态编码并产生动作分布。训练入口包括[行为克隆](../python/taverngym/bc_train.py)与 [PPO](../python/taverngym/ppo_train.py)。特定实验会冻结额外的[训练脚本](../tools/high_pressure/train_v13.py)、卡表和对手库。

## 测量边界

单线程基准包含 Rust 规则执行与内置策略。训练吞吐还包含环境采样、模型推理、数据回传和参数更新。两类数字应分别报告。桌面回放读取可见信息，不能以模拟器隐藏状态填补缺失观测。
