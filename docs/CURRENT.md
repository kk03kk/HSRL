# HSRL 当前状态与接手步骤

**2026-12-07，UTC+8。** 当前有独立配对证据支持的综合模型和 Windows 默认模型均为 **Research-13030**。最近完成的训练端点是 **14015**。当前研究场为 **V3.0**，其冻结基线为 **8941**。真正的天梯净上分仍待连续实机样本验证。日期之后接手，先读作业回执刷新本页。

| 需要的对象 | 到哪里取 | 用途 |
| --- | --- | --- |
| 现役规则、轮子、两套战团库、8941 参照 | [现役指针](../deploy/37.2-active.json) 的 `next_training` 指向本轮三段，`simulation_release` → [V3.0](../deploy/37.2-v3.0.json)，[150 次规则](../deploy/37.2-recruit-150.json) | 引擎 `94e161e04efe2e96`，十族抽五，七席按回合回放。 |
| 13030 推理包和完整断点 | [12005 段登记](../deploy/37.2-v3-12005-next.json) 的 `artifacts` 加 `result.policy` 或 `result.checkpoint` | 推理包 SHA 以 `7c54120456f8` 开头，完整断点以 `d28424547e0b` 开头。 |
| 正在推进的三段和段末成绩 | [13030 九小时登记](../deploy/37.2-v3-13030-nine-hour.json) 的 `artifacts`、作业 ID 和 `completed_segments` | 每段各 3 小时，第二段继承 14015。三段均对同一份 13030。预先指定的主要比较为第三段对 13030。 |
| 诊断参照 | [九小时复核](reports/37.2-v3-nine-hour-results.md)、[9835](reports/37.2-v3-8941-explore-2h.md)、[攻略口径](reports/37.2-guide-lineups-13030.md) | 10998 看路线覆盖，8941 看无机械赢法，9835 看保底与争冠的权衡，12005 用于相邻端点复核。 |
| 实机归档、控制台与回退 | [桌面手册](../desktop/README.md)。本机 `runs/deployment/37.2-official/active.json` 指定包，包内 `desktop-roster.json` 给出默认模型 | 先读 `session.json`、`result.json`、`acceptance.json`。相同对局可能分为数段。历史版本仍可从选择器复验。 |

## 接手时先读运行状态

Windows 项目根运行 [AGENTS 的连接探测](../AGENTS.md#接手时的第一轮核对)。NUS 登录后在项目根运行以下只读命令。含有提交、训练或评测动作的控制器属于实验执行入口。

```bash
cd ~/projects/HSRL
work=$(python3 -c 'import json; print(json.load(open("deploy/37.2-v3-13030-nine-hour.json"))["artifacts"])')
squeue -j 1276981,1276982,1276983,1276988,1276990
sacct -X -j 1276981,1276982,1276983,1276986,1276988,1276990 -o JobID,State,ExitCode,Start,End
ls "$work"/seg*/endpoint.json "$work"/seg*/paired-results.json
(cd "$work" && sha256sum --quiet -c campaign.sha256)
```

作业离开队列后从 `sacct` 查结束状态。只有已完成的段才应有两份段末 JSON。完整断点、模型包和每段的 `endpoint.json` 在同一个段目录，末尾一个增加中的 `iteration-*.json` 只表示训练进度。登记内相对于项目的 `artifacts` 和相对于段的 `training/latest.pt` 须依次拼接。种子使用 Python 整数或原始十进制字符串保存。

**训练。** 在独立目录从最近获准的完整断点恢复模型、AdamW、CPU/CUDA 随机状态和下一局种子。新的起点核对 `continuation.sha256`、`inputs.sha256` 和 `start.sha256`，再校验冻结 wheel 的原生指纹、配方及训练库。起点的 `start.sha256` 记录第一次更新前的字节，运行后用父段不可变端点核对。当前段 `latest.pt` 每轮原子替换。查看逐轮 JSON 的对局数、连续种子、旧概率复算、终局、轮末 KL 及更新时间。单次中断按已用墙钟与存档核账后另立恢复目录。当前三段已由依赖链调度。[训练入口](../tools/high_pressure/train_v13.py) · [三小时封存入口](../deploy/slurm/v3_reviewed_segment.sh)

**评测。** 使用冻结的 holdout 库，同种子、同座位、同五族大厅，CPU BF16 贪心，每片 30 局。当前九小时的 `campaign.sha256` 覆盖评测代码、合同与面板。12005 跟进段另有 `eval-inputs.sha256`。成绩在训练端点和全部评测分片完成后读取。在计算节点或已复制全部分片的 Windows 上，运行 `python tools/high_pressure/check_v3_panel.py <本轮目录> seg1` 可只读重算分差、聚类区间和八个名次。后两段完成后相应使用 `seg2`、`seg3`。当前面板合同中沿用的 8941 历史名次表另有自己的种子，当前结果从各段分片及 `paired-results.json` 取。[核对工具](../tools/high_pressure/check_v3_panel.py)

**Windows。** 在独立进程运行 `HSRL-Live.cmd --check` 核对默认权重、原生库、游戏构建及练习首步。模拟研发使用 V3.0 指纹。控制台加载其签名发布包 `607cc8252519601f`，实机 150 次预算等规则通过适配层编码。离线复查先运行 `python tools/live_replay/audit_recorded_observations.py <match目录>`，再用 `python tools/replay_desktop_decisions.py <match目录> --model Research-13030`。有真实客户端会话时核对模型选择、实体绑定、实际提交、客户端结算和整局验收。控制台「仅看无人验收通过」适合复核历史样本。研究汇总还须报告同期接管、失败、失访与总开局数。[观测复核](reports/37.2-windows-observation-parity.md) · [执行失败复盘](reports/37.2-windows-action-retry.md)

**归档与发布。** NUS 的 `artifacts/` 保存冻结运行，`~/projects/HSRL-Archive/catalog/global-audit-20261207/` 保存本次服务器审计索引与断点哈希。Windows 的 `runs/research/37.2-global-audit-20261207/` 留有对应私有核对材料。GitHub 从公开 main 建普通快进提交。源码、脱敏汇总和登记可随仓库分发。私有模型、两套库、逐行动账本、截图和设备凭据由资产根管理。新补丁按[迁移流程](WORKFLOW.md#新补丁怎么接入)另建合同。

[全项目审计](reports/37.2-global-audit-20261207.md) · [真实棋力研究路线](REAL_PLAY_ROADMAP.md) · [研发入口及历史](HSRL.md)
