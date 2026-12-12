# 当前状态 · 2026-12-12

**已暂停，等待用户审核。** 最后一次查队列时无训练或评测在跑。未安排下一段，勿重提旧作业。[研究与建议](reports/37.2.2-review.md) · [端点与哈希](../deploy/37.2.2-lv5.json) · [千局评测合同](../deploy/37.2.2-lv5-eval.json)

| 范围 | 当前可核实的状态 |
| --- | --- |
| 开发源码 | main 的引擎指纹为 `6789c9fd41876cbd`。格式和等价代码整理前的提交 `30c4553` 保留 LV5 引擎源码，复现实验用原冻结 wheel。 |
| 训练环境 | 37.2.2-hsrl，runtime-v3，指纹 `33aa445f1ed242f0`，4127 浮点、130 牌槽、335 动作。训练用 LV5 原版全种族十抽五。runtime-v4 和 LV4 v2 属于独立实验，存在同席英雄漂移，未批准训练。 |
| 最后完整段 | 40388，作业 1305767，seg4 有 endpoint.json。 |
| 最新可读断点 | 40909，作业 1310292 被取消，seg5 无 endpoint。独立只读副本 `artifacts/audits/37.2.2-recovery-40909/checkpoint.pt`。CPU 严格加载及有限值通过，尚未做 GPU 恢复冒烟。 |
| 评测 | 1310828 完成，40909 在反复检查的 LV5 千局面板均名 3.014。旧 eval/frozen 中临时权重已移除。新合同指向同 SHA 的只读副本。 |
| Windows | `runs/deployment/37.2-official/active.json` 指向的包内 desktop-roster.json 默认 Research-27220，指纹 `607cc8252519601f`。独立于研究环境。 |

## 接手时先读运行状态

按 [连接步骤](NUS.md#连接)进入 NUS。下列命令在项目根运行，日期和作业号按新登记更新。

```bash
git status -sb
git rev-parse HEAD
squeue -u "$USER"
sacct -X -j 1305764,1305765,1305766,1305767,1310292,1310828 -o JobID,State,Elapsed
cd artifacts/audits/37.2.2-lv5-ten-cont
head -8 seg4/endpoint.json
head -12 seg5/training/iteration-40909.json
tail -8 eval/final-1310828.out
```

[总指针](../deploy/37.2-active.json)的 research_status 指向研究登记，simulation_release 仅供历史诊断，next_training 为空。其余早期交付字段保留以支持旧工具。旧版起点见 [37.2.2 迁移](reports/37.2.2-lv1-ten-cont.md)、[换版经验](reports/37.2.1-training-lessons.md)、[历史存储清单](reports/37.2.1-storage-20261209.md)。
