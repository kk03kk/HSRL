# 当前状态 · 2026-12-13

已进入[自主研发模式](AUTONOMY.md)。用户授权持续研究、项目调整、训练、评测和实机测试，无需逐项确认。每轮以用户最新指示、私有日志、候选登记和实际回执为准。重点是可见信息下的决策质量，低分段成绩仅供诊断。

**实机基线 41969，复训父本 44082。** [前四段及六项评测完成](reports/37.2.2-night-46270.md)，46270 未晋级。用户授权暂停旧线并自主研究训练，s5–s7 已挂起，勿自动释放。[升本研究及新训练](reports/37.2.2-cool13.md) · [登记](../deploy/37.2.2-direct-v1.json) · [历史 41653 未晋级](reports/37.2.2-direct-v1.md)

| 范围 | 接手说明 |
| --- | --- |
| 模拟 | 37.2.2-hsrl。main 的候选指纹 67c734c928ddac2e，4707 浮点、130 牌槽、335 动作。旧真人库和 Windows 40909 旧包的冻结指纹 53d4342d65c4f5e0，4127 浮点。不要混用权重。 |
| 父本 | 原始完整断点位于审计根的 37.2.2-recovery-40909/checkpoint.pt。候选目录内 tier40909.pt 是迁移副本。tier41653.pt 只作历史研究。验收不覆盖原件。 |
| 短测 | 1312240 已在 smoke-ready 通过 SMOKE_ALL_OK，20 轮、5,120 局，最大 KL 0.00422，零替补。不得以短测产物替换父本。 |
| 正式 | [Cool13 端点 45148 未晋级](reports/37.2.2-45148.md)。1318126 完成 1,066 轮。两组整局评测及决策复核完成，新种子配对均名改善 −0.102 [−0.189, −0.016]。停止该线。 |
| 已验收 | [Anchor13 端点 45033](reports/37.2.2-45033.md) 完成 951 轮，58,024,910 次决策，零替补。新种子对 44082 提升 +0.085 [−0.002, +0.172]，未达到晋级标准。保留作对照。无机械保分改善，高本争冠未证实。正式目录 night/sAnchor13。不要释放旧线。 |
| 下一阶段 | [自然续玩课程](reports/37.2.2-natural-curriculum.md)已从 4,032 局验证 1,792 个起点，其中训练 1,138、开发 396、留出组合 258。CPU 两批 PPO 小批量更新后回滚，未保存新权重。用 naturalFocus13 与 choiceSample13、choiceGrad13 接续。准备从 44082 混合正常开局和专项续玩，先做冻结及 GPU 冒烟，未提交新长训。 |
| 并行课程 | [两批无机械练习](reports/37.2.2-lesson13.md)共 535 个训练起点、167 个开发起点。[19 条流派复核与手速鱼人](reports/37.2.2-guide-dec13.md)已完成。独立 114 局未复现催买标志牌的收益。[园丁候选 3e0f700afe7d409e](reports/37.2.2-gardener.md)通过构建和 768 对重放，未启用。13 个旧专项前缀有 3 个失效。保留 Anchor13 冻结评测和旧分类。 |
| 成型练习 | [手速亡灵单回合诊断](reports/37.2.2-weaver.md)和[自然对局分支](reports/37.2.2-natural-undead.md)已完成。[128 个自然开局补发组件](reports/37.2.2-offer-undead.md)验证了完整转型练习。提前凑齐三核心未稳定改善名次，同时保护纺织工和断手会压缩经济循环，结论受操作预算影响。不据此做保牌或卖牌教学。独立研究包 5439b1240119b1e8 不用于正式训练。 |
| 决策诊断 | [一金刷新](reports/37.2.2-roll13.md)、[升本信号](reports/37.2.2-credit13.md)、[配合牌反事实](reports/37.2.2-mech13.md)。219 个起始局中强制买牌的均名改善 +0.024 [−0.242, +0.291]。不直接教学。 |
| Windows | runs/deployment/37.2-official/active.json 指向 Research-41969，4707 浮点、CPU BF16 贪心，客户端 37.2.2.260263。[发现与执行审计及两局复测](reports/37.2.2-live-41969.md)已更新。两局服务器选牌 37/37 有回执，另有 T9 手动抉择与 T12 技能误挂起。已离线修复，重开控制台后待实机复核。模型回退用 runs/deployment/staging/live41969/switch.py --rollback。[40909 旧局](reports/37.2.2-live-40909.md) |
| 归档 | 旧 1311288 的 endpoint.json、course-health.json 和 eval/verdict.json 在 37.2.2-human-40909 下。原始评测、私有日志与模型保留在两端各自的资产目录。 |

## 接手先核对

按 [NUS 连接手册](NUS.md#连接)进入项目根。以下为只读操作。

```bash
git status -sb
squeue -u "$USER"
cd artifacts/audits/37.2.2-direct-v1
sacct -X -j 1313144,1314513,1314547,1314548,1314549,1314550,1314551,1314552,1314553,1314554,1314555,1314556,1315731,1315732,1315733 -o JobID,State,Elapsed
cat night/receiptnight.txt night/receipt567.txt
sacct -X -j 1318961,1318973,1318983,1319006,1319003,1319007,1319011 -o JobID,State,Elapsed
sacct -X -j 1319033,1319084,1319086,1319090,1319098,1319117,1319121,1319122 -o JobID,State,Elapsed
sacct -X -j 1319201,1319205,1319207,1319238,1319239,1319240,1319241,1319243 -o JobID,State,Elapsed
ls night/{sAnchor13,evalAnchor13,freshAnchor13}/{continuation,endpoint,course-health,comparison,stats}.json 2>/dev/null
sacct -X -j 1315731,1315732,1315733,1318014,1318052,1318126,1318127,1318128,1318215,1318221,1318428,1318569 -o JobID,State,Elapsed
ls night/{sCool13,evalCool13,freshCool13}/{continuation,endpoint,course-health,comparison,stats}.json 2>/dev/null
ls night/{s?,base?,fresh4,stress4}/{course-health,comparison,stats}.json 2>/dev/null
tail -20 smoke-ready/slurm-1312240.out
cat tier40909.migration.json
(cd train-ready && sha256sum -c static.sha256 && sha256sum -c inputs.sha256)
cat ../37.2.2-human-40909/eval/verdict.json
```

[总指针](../deploy/37.2-active.json)的 research_status 是候选收据，simulation_release 保留旧版完整运行合同，next_training 为空。历史材料见[系统审计](reports/37.2.2-system-audit-20261212.md)、[训练回顾](reports/37.2.2-review.md)和[存储清单](reports/37.2.1-storage-20261209.md)。
