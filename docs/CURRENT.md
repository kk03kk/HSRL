# 当前状态 · 2026-12-12

[系统审计与切换条件](reports/37.2.2-system-audit-20261212.md)已完成，涵盖本地实机日志、观测反例、补丁核对与对手降本统计。重构待审核，不改当前作业。

用户已批准并启动从完整断点 40909 接续的单段训练。正式作业为 1311288，墙钟三小时，之后仅评测。查[登记](../deploy/37.2.2-human-40909.json)的 campaign.jobs 和实时队列，勿重复提交。[战斗回放、基线与裁定](reports/37.2.2-human-40909.md) · [37.2 训练回顾](reports/37.2.2-review.md) · [此前 LV5](../deploy/37.2.2-lv5.json)

| 范围 | 已核实的状态 |
| --- | --- |
| 实验 | 37.2.2-hsrl，全种族十抽五，七席真人来源战团，T8–14 用 P60，取消合成专项，原 PPO。4127 浮点、130 牌槽、335 动作。 |
| 运行源码 | 指纹 `53d4342d65c4f5e0`，使用实验根下 project/runtime。对应 `30c4553` 和[补丁](../deploy/37.2.2-human-40909.patch)。main 开发引擎为 `6789c9fd41876cbd`，旧 LV5 为 `33aa445f1ed242f0`。 |
| 父本 | 1310292 在 40909 中断，无段末回执。独立副本 `artifacts/audits/37.2.2-recovery-40909/checkpoint.pt` 通过 CPU 核对及 GPU 短测。短测与正式段分别恢复父本。此前最后有段末回执的是 40388。 |
| 评测 | 40909 在新旧各 3000 局均名 2.434、2.995。两套段末以同场配对差判断迁移。此前 LV5 千局的 3.014 不参与判定。 |
| Windows | `runs/deployment/37.2-official/active.json` 当前本机默认 Research-40909，客户端 37.2.2.260263，指纹 `53d4342d65c4f5e0`。[实机回执](reports/37.2.2-live-40909.md)记录 T9 发动误换位，待修复。 |

## 接手时先查状态

按 [NUS 连接手册](NUS.md#连接)进入项目根。以下为只读操作。训练中可以看到 iteration 文件，正常收尾后才有 course-health.json 和端点评测。

```bash
git status -sb
squeue -u "$USER"
cd artifacts/audits/37.2.2-human-40909
sacct -X -j "$(cat train.job eval/*-end.job eval/verdict.job | paste -sd,)" -o JobID,State,Elapsed
ls -v train/training/iteration-*.json | tail -3
head -18 train/course-health.json
cat eval/verdict.json
```

[总指针](../deploy/37.2-active.json)的 research_status 和 simulation_release 指向同一份父本评测及运行登记。next_training 为空，避免误续。核对 endpoint.json、course-health.json、两套 comparison.json 和终局报告后再判断是否晋级。历史资料见[迁移记录](reports/37.2.2-lv1-ten-cont.md)、[换版经验](reports/37.2.1-training-lessons.md)、[历史存储清单](reports/37.2.1-storage-20261209.md)。
