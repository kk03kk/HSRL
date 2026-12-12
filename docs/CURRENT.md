# 当前状态 · 2026-12-12

**保留 40909。** 旧三小时作业 1311288 从 40909 续到 41653，双面板及裁定已完成，未晋级。[结果、实机与下一阶段](reports/37.2.2-direct-v1.md) · [新登记](../deploy/37.2.2-direct-v1.json) · [上段冻结登记](../deploy/37.2.2-human-40909.json)

| 范围 | 接手说明 |
| --- | --- |
| 模拟 | 37.2.2-hsrl。main 的候选指纹 67c734c928ddac2e，4707 浮点、130 牌槽、335 动作。旧真人库和 Windows 的冻结指纹 53d4342d65c4f5e0，4127 浮点。不要混用权重。 |
| 父本 | 原始完整断点位于审计根的 37.2.2-recovery-40909/checkpoint.pt。候选目录内 tier40909.pt 是迁移副本。tier41653.pt 只作历史研究。验收不覆盖原件。 |
| 短测 | 1312240 已在 smoke-ready 通过 SMOKE_ALL_OK，20 轮、5,120 局，最大 KL 0.00422，零替补。不得以短测产物替换父本。 |
| 正式 | 已获批准，train-ready 于 18:11 提交作业 1313144，交接时等待资源。首段用 Base、全十族均匀抽五，七席真人库，单卡 H100 三小时。用户接管排队与启动监控，未排后续作业，勿重复提交。 |
| Windows | runs/deployment/37.2-official/active.json 指向 Research-40909 研究包，客户端 37.2.2.260263。首按、发动释放、抉择与技能计数已修改，未开启第二局实机。[原局证据](reports/37.2.2-live-40909.md) |
| 归档 | 旧 1311288 的 endpoint.json、course-health.json 和 eval/verdict.json 在 37.2.2-human-40909 下。原始评测、私有日志与模型保留在两端各自的资产目录。 |

## 接手先核对

按 [NUS 连接手册](NUS.md#连接)进入项目根。以下为只读操作。

```bash
git status -sb
squeue -u "$USER"
cd artifacts/audits/37.2.2-direct-v1
sacct -X -j 1312240,1313144 -o JobID,State,Elapsed
tail -20 smoke-ready/slurm-1312240.out
cat tier40909.migration.json
(cd train-ready && sha256sum -c static.sha256 && sha256sum -c inputs.sha256)
cat ../37.2.2-human-40909/eval/verdict.json
```

[总指针](../deploy/37.2-active.json)的 research_status 是候选收据，simulation_release 保留旧版完整运行合同，next_training 为空。历史材料见[系统审计](reports/37.2.2-system-audit-20261212.md)、[训练回顾](reports/37.2.2-review.md)和[存储清单](reports/37.2.1-storage-20261209.md)。
