# 当前状态 · 2026-12-13

[自主研发手册](AUTONOMY.md) · [候选登记](../deploy/37.2.2-direct-v1.json) · [评测规范](WORKFLOW.md)

**主线是提升模型决策能力。** 当前训练父本 44082，Windows 基线 41969。自主实机测试已关闭，重新开放须用户明确通知。研发与离线评测继续。

## 现在要决定什么

[Mix13 自然续玩](reports/37.2.2-natural-curriculum.md)从 44082 独立冻结，501 个高本训练起点，CPU 已核对完整混合批次和替换种子。GPU 冒烟 1320726 → 验收 1320727，查登记 mix13 和实际回执。仅 sMix13c 待验收后考虑提交，旧 sMix13 不用。active_cycle 仍跟踪最近正式段 Anchor13。

验证正常开局为主、穿插高本经营练习能否提高自然成局和争冠能力，同时保留低本保分。先确认混合采样、断点和更新正确，再用同一修正版引擎对照 44082，检查新局迁移与完整名次。训练批次均名不用于晋级。

运行 `python tools/nus/research_cycle.py`，对照私有交接和登记，单独查主线中尚未进入 active_cycle 的作业及其落盘回执。历史作业按需从报告追溯。

## 运行环境与最近证据

| 范围 | 接手说明 |
| --- | --- |
| 模拟 | 37.2.2-hsrl。main 的候选指纹 67c734c928ddac2e，4707 浮点、130 牌槽、335 动作。旧真人库和 Windows 40909 旧包的冻结指纹 53d4342d65c4f5e0，4127 浮点。不要混用权重。 |
| Windows | runs/deployment/37.2-official/active.json 指向 Research-41969，4707 浮点、CPU BF16 贪心，客户端 37.2.2.260263。[发现与执行审计及两局复测](reports/37.2.2-live-41969.md)已更新。两局服务器选牌 37/37 有回执，另有 T9 手动抉择与 T12 技能误挂起。已离线修复，重开控制台后待实机复核。模型回退用 runs/deployment/staging/live41969/switch.py --rollback。[40909 旧局](reports/37.2.2-live-40909.md) |
| 已验收 | [Anchor13 端点 45033](reports/37.2.2-45033.md) 完成 951 轮，58,024,910 次决策，零替补。新种子对 44082 提升 +0.085 [−0.002, +0.172]，未达到晋级标准。保留作对照。无机械保分改善，高本争冠未证实。正式目录 night/sAnchor13。 |

[前四段 46270](reports/37.2.2-night-46270.md)与 [Cool13 45148](reports/37.2.2-45148.md) 均未晋级。旧第 5–7 段已在启动前取消，保留历史登记和成果。

按需查阅[园丁修正](reports/37.2.2-gardener.md)、[自然局分支](reports/37.2.2-natural-undead.md)、[流派复核](reports/37.2.2-guide-dec13.md)、[配合牌反事实](reports/37.2.2-mech13.md)、[升本信号](reports/37.2.2-credit13.md)、[系统审计](reports/37.2.2-system-audit-20261212.md)和[存储清单](reports/37.2.1-storage-20261209.md)。
