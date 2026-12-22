# 项目暂停交接 · 2026 年 12 月 22 日

**项目暂停，保留全部恢复条件。** 不自动续训、评测或实机测试。收尾时 NUS 用户的 Slurm 队列为空，最后两批验证与汇总均成功。小时兜底已删除，两端均有本机私有标记 `runs/autonomy/PAUSE`。标记供遵循项目运行手册的流程识别，不能阻止绕开手册的手动提交。

## 回来后先读这三份

1. [当前状态](CURRENT.md)记录各阶段衔接和最后决策。旧文档里的“当前”“待启动”和排期只对应写作当天。
2. [最后一轮报告](reports/37.2.2-growth22.md)解释模型实际掌握的玩法、升本分叉实验和未解决的问题。[明细表](reports/37.2.2-growth22-tables.md)包含逐模型八名分布和终局阵容。
3. [候选登记](../deploy/37.2.2-direct-v1.json)里看 `project_pause` 与 `growth_20261222`。旧 `active_cycle` 是历史工具的索引，不能据此重开作业。

## 从哪一个模型接手

最后基线为 37.2.2-hsrl，十抽五、七名回放对手。下表目录相对于 NUS 的 `artifacts/audits/37.2.2-direct-v2/`。

|用途|目录|恢复时注意|
|---|---|---|
|综合评测基准 53796|`s3main01/snap150/`|以此为比较起点，尚未决定下次训练父模型|
|成长教学 Y50，53846|`s4ymain01/snap50/`|祭司和火铸配合有进步，未证实综合更强，未部署|
|Y75，53871|`s4ymain01/snap75/`|成型更多，开发集均名退步。不要误把最后一轮当首选|
|Safe100|`s2safeCtl01/policy.pt`|仅推理对照，不用作完整续训断点|
|旧基准 53146|`p16/`|保留历史对照，不能据此推断 Windows 正在用哪个模型|

前三个快照目录按 `ready.json` 核对迭代号、种子游标及两个 SHA-256。推理用 `final-policy.pt`，续训看 `latest.pt` 与当时的完整运行合同。Y50 的阶段清单在 `s4ymain01/sealed-1389460/`，工作目录已续到 Y75。不同分支有重名迭代号。

## 文件放在哪里

公开代码和文档在 main。两个工作区的资产都按原目录保留，文件位置参与冻结合同和回执校验。以下清单只作查找入口，不复制大文件。

|位置|内容|
|---|---|
|Windows 的 `desktop/`、`tests/`|实机实现及测试，暂停前的 22 个修改文件与 7 个未跟踪文件保持原状，尚未纳入公开版本|
|Windows 的 `runs/maintenance/pause-20261222/`|私有目录清单、恢复说明和经校验的 `windows-worktree.zip`。仅存上述 29 个源文件、差异与校验清单。与原件同盘，不能防硬盘损坏|
|Windows 的 `runs/autonomy/dec22/results/`|开发、终验、行为重放、分叉与末次选择器汇总。私有流水在上一级 `HANDOFF.md`|
|Windows 的 `runs/deployment/`、`runs/live/`、`outputs/`|本机部署资产、实机记录和导出物。此次未接入模型、未读取实机对局、未改动游戏目录|
|NUS 的 `runs/maintenance/pause-20261222/`|资产、研究目录、关键作业状态和摘要索引。`from-direct-v2.sha256` 以本页模型根目录为校验起点|
|NUS 的 `artifacts/data/`、`artifacts/warband/`、`artifacts/worktrees/`、`artifacts/archive/`|数据、战团库、冻结检出与历史归档。完整分类见[项目文件框架](PROJECT_LAYOUT.md)|

NUS 模型根目录下的主要证据如下。每组保留对应的 `receipts.sha256`。

|目录与文件|用途|
|---|---|
|`s4lock01/selected`、`s4closing01/comparison.json`|锁模及 11,999 对有效终验，历史一局替补不计入配对|
|`s4playfinal01/play.json`|同局行为证据，包括 6,020 对无机械开局|
|`s4yforkread01/fork.json`、`s4ymissread02/miss.json`|8,192 个训练池开局的决策分叉，不能当作独立验收|
|`s4ylearn03/fit.json`、`s4yselread01/sel.json`|补牌回归模型及 65,536 对专项验证，未采用|

## 恢复步骤

1. 等项目负责人明确恢复。先按 [NUS 连接手册](NUS.md)探测连接，两端检查 Git 和 Slurm。Windows 的实机文件有未提交差异，不能直接重置或覆盖。
2. 阅读[错题本](MISTAKES.md)及[研发入口](HSRL.md)。先确认当前游戏版本、规则、卡池、观测和动作空间。版本变化时按[迁移流程](WORKFLOW.md)重新验证，旧权重只作历史参照。
3. 核对模型与原始回执，确定新的研究任务后再分别解除两端的 `runs/autonomy/PAUSE`。不恢复旧定时任务，不运行旧控制器的提交命令。
4. 若仍研究同版本，优先检查法术商店恶魔能否完成从施法养店到吞食兑现的连续操作。只有正常开局能提高整局表现才考虑扩训。实机另行安排。
