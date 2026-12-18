# HSRL 的 NUS 工作区

日常工作目录仅用 `~/projects/HSRL` 的 main，跟踪 origin/main。旧 HSRL-3722 的源码可从 `artifacts/archive/HSRL-Archive/main-20261212/3722.bundle` 追溯。见[协作约定](../AGENTS.md)和[现役登记](CURRENT.md)。

NUS 负责构建、数据、训练和模拟评测，归档放在项目内的 `artifacts/archive/`。Windows 的 `D:\HSRL` 用于练习场、核对推理权重、日志回放和实机验证。Windows 的 SSH 配置提供连接。见[项目目录](PROJECT_LAYOUT.md)。

当前作业与下一步见[运行交接](CURRENT.md#现在要决定什么)，各段清单见[候选登记](../deploy/37.2.2-direct-v1.json)。

## 连接

在 Windows 的 HSRL 项目根目录运行以下命令。第一条独立探测登录节点。探测失败时运行第二条，随后再探测一次。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/nus/tunnel.ps1 -Probe
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/nus/tunnel.ps1
```

自愈脚本来自 HSAI 已验证的连接流程。它用 Windows OpenSSH 的 `hsai-bastion` 别名连接跳板，并为 `hsai-nus` 别名在本机回环地址建立 `2222` 端口转发。两个别名和已信任的主机密钥由 Windows 用户的 SSH 配置提供。脚本复用此前登记的 Windows 用户级 DPAPI 凭据，运行时可独立于 HSAI 工作区。转发进程在后台运行，探测通过后可以关闭终端。已提交的 Slurm 作业由 NUS 管理。

跳板只提供系统 OpenSSH 不支持的密钥交换算法时，自愈脚本使用现有 Git for Windows 自带的 OpenSSH 尝试一次，沿用同一用户配置和已知主机密钥文件。

- 用同一个入口的 `-Verify` 在临时端口验证凭据和真实登录。主隧道可以继续处理 SSH 会话。
- 失败时先检查跳板和 NUS 网络，再查看 `runs/nus-tunnel/` 下的转发日志。确认凭据尚未登记或已失效时，由用户在自己的 Windows PowerShell 终端运行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/nus/tunnel.ps1 -Setup`。
- 登录后用 `pwd`、`git status --short --branch` 和 `git rev-parse HEAD` 核对工作区及版本。

## 接入上游和建基线

每次接入新上游时先记录 URL、完整提交、上游分支、游戏补丁和卡表版本。用独立冻结检出验证新版本，保留旧运行所需的 wheel 和产物。两端只维护 main。历史演练使用的上游提交为 `1c2086a997afde46d68c6c5992cab194ddcfce88`。

## 构建和冒烟测试

新作业按[自主研发手册](AUTONOMY.md)和[提交自检](MISTAKES.md#提交训练评测前的自检清单)执行。以活动段的冻结源码、引擎指纹、规则和运行回执为准。以下版本化命令和路径用于复现，不能直接套用到新训练。

历史 V3.0 使用引擎 `94e161e04efe2e96`、8941 权重和独立 3000 局面板。训练库、留出库和带优化器断点在 [V3.0 登记](../deploy/37.2-v3.0.json)，计算节点复测命令见 [V3.0 基线](reports/37.2-v3-baseline.md#资产与复现)。

历史 V2.1 使用引擎 `5976fa5d66d28685`。运行时位于 `artifacts/audits/37.2-percentile-finale-20261205/`，重放九小时实验使用每段目录中的配方。历史 V1.3 使用引擎 `12fa9cbb4e90ee40` 和该版冻结检出。[V2.1 登记](../deploy/37.2-v2.1.json) · [V1.3 登记](../deploy/37.2-v1.3.json)

以下示例基于 37.2-hsrl。复验旧补丁使用原运行的冻结检出、轮子和种子，相关位置见 [37.0.3 收尾报告](reports/37.0.3-closeout.md)。

登录节点只做轻量操作。以下命令在登录节点准备冻结检出并提交 CPU 作业，编译和测试由 Slurm 执行。

```bash
cd ~/projects/HSRL
git status --short --branch
commit=$(git rev-parse HEAD)
release="$PWD/artifacts/releases/$commit"
run="$PWD/artifacts/bootstrap/$(date -u +%Y%m%dT%H%M%SZ)-${commit:0:12}"
mkdir -p "$PWD/artifacts/releases"
if [ ! -d "$release" ]; then
    git worktree add --detach "$release" "$commit"
fi
mkdir -p "$run"
sbatch --chdir="$release" --output="$run/slurm-%j.log" \
    "$release/deploy/slurm/bootstrap.sh" "$run"
```

用 `squeue -u "$USER"` 看当前状态，用 `sacct -j <作业号> --format=JobID,State,ExitCode,Elapsed` 查最终结果，失败时读对应日志。脚本在独立 Python 环境构建 Linux release wheel，安装后直接验证轮子和对局，再运行上游 Python 测试。运行目录保留 wheel、哈希、环境版本、固定种子结果和作业日志。构建产物留在共享盘。

GPU 作业提交前用 `sinfo` 查分区和时限，并在作业内记录实际 GPU 型号和显存。CPU 建基线作业使用 `normal`，无需申请 GPU。作业依赖卡住时，先查前置作业是否成功及其输出路径是否可写。

## 正式 37.2 训练和评测

已完成的九小时训练从 [V2.1 登记](../deploy/37.2-v2.1.json) 的第 5513 轮完整断点启动，推理、采样和 PPO 都使用纯主模型。V2.1 训练库及独立留出库绑定各自的 SHA-256。三小时整卡分段调用 [纯主模型入口](../deploy/slurm/headless_segment.sh)，段末评测和续训决策由 [V2.1 Slurm 工作流](../deploy/slurm/v21_campaign.sh)管理。作业和评测门槛见 [V2.1 九小时训练](reports/37.2-v21-9h.md)。

历史 V2.0 第 3680 轮带经济头入口见 [V2.0 登记](../deploy/37.2-v2.0.json) 和 [V2.0 续训前审计](reports/37.2-v20-continuation-audit.md)。

### V1.3 历史入口

历史 V1.3 使用 [V1.3 登记](../deploy/37.2-v1.3.json)。以下入口默认加载第 2734 轮策略包。评测历史候选时，传入封存推理包的绝对路径和 SHA-256 参数 `--policy` 及 `--policy-sha256`。

```bash
cd "$HOME/projects/HSRL"
sbatch -p gpu --gres=gpu:h100-47:1 -c 8 --mem=32G -t 00:12:00 --array=0-3%2 \
    deploy/slurm/v13_evaluate.sh "$PWD/artifacts/evaluations/v13-$(date +%Y%m%d-%H%M%S)"
```

四个分片完成后，用 `python3 tools/high_pressure/score_v13.py "$PWD" --candidate <分片输出目录>` 复核固定种子、模型和场地，汇总配对分差。当时的入口迁移状态及配方见 [V1.3 续训审计](reports/37.2-v1.3-training-preflight.md)。

### 历史 37.2 作业复现

本轮以 B312-R2-P6 为亲本的主线使用隔离的研究目录。其训练断点、等预算对照、独立评测和恢复方式见 [B312 奖励续训记录](reports/37.2-b312-reward-mainline.md)。

`deploy/37.2-active.json` 的初始交付字段用于复现这条旧线。下列入口核对当时的权重、卡表、战团库和断点。训练从 `training/<lineage>/latest.pt` 恢复，目标轮次上限 96。

```bash
cd "$HOME/projects/HSRL"
export HSRL_REPLAY_HISTORICAL=1
run=$(python3 -c 'import json;print(json.load(open("deploy/37.2-active.json"))["audit"])')
train_job=$(sbatch --parsable -p gpu --gres=gpu:h100-96:1 -c 8 --mem=48G -t 02:00:00 \
    -J hsrl-37.2-ppo -o "$run/ppo-%j.log" deploy/slurm/official_372.sh train 16)
# 训练作业自行校验正式包。成功保存第 16 轮断点后才启动两个评测作业。
for panel in mirror warband; do
    sbatch --dependency="afterok:$train_job" --kill-on-invalid-dep=yes \
        -p gpu --gres=gpu:h100-47:1 -c 8 --mem=48G -t 00:40:00 \
        -o "$run/dev-$panel-%j.log" deploy/slurm/official_372.sh evaluate 16 "$panel"
done
```

原始正式配方申请 `gpu:h100-96:1`，按完整 NVIDIA H100 NVL 验收。纠错研究另有显式登记的 `H100-NVL-full-or-3g.47gb` 配方，允许完整 H100 NVL 或 H100 NVL MIG 3g.47gb。从原断点恢复时保留采样、Adam 及随机状态，在预检回执中记录本次实际设备。先在同一分配内核对真实可用显存、完整终局及旧策略概率复算，再用该断点训练。第二段纠错在这个分区配置下完成了 52 轮。[纠错研究](reports/37.2-systematic-correction.md)

开发评测也可使用 H100 分区 GPU。原节点 `xgpi0` 在合法卡牌索引上重复触发 CUDA embedding 断言，正式 Slurm 入口已排除该节点。完整 H100 的 `xgpi10` 和分区 GPU 的 `xgpi14` 均对捕获的同一输入通过了 32 次与 CPU 逐值相同的查表。

冻结目录中的 `public-confirmation.json` 登记配对大厅、座位和独立整局种子。`banks.sha256` 固定重新核验的训练与留出战团，每种大厅前 14 回合有七条以上自然来源，第 15 至 100 回合有独立的同回合后备来源，`release/` 保存晋级清单及推理权重。

后续开发评测的输出在活动清单指定的 `development_audit/development-eval/iteration-NNN/<lineage>/`。全 2713 对手场与七席战团场各有 1,008 个固定整局种子。七席场使用重新验证的 6,035 个历代策略、教师及后备来源局。两个场景都使用正式训练目录中的同一轮快照。[正式 37.2 交付回执](reports/37.2-launch-qualification.md)

新 B312 实验使用 [37.2 火石校准库登记](../deploy/37.2-firestone-banks.json)。训练使用其中的 `training.arena_plan`，评测使用独立留出文件和整局种子。登记保存各库的哈希、冻结验收清单及旧库位置。原发布入口可复现既有基线。 [火石校准构建与验收](reports/37.2-firestone-banks.md)

V1.0 研发断点、冻结七席场和下一段预算见 [V1.0 训练配方](reports/37.2-v1.0.md)。

V1.1 对应第 1880 轮，当时 PPO 与正式评测采用同一套 HSRL Score 奖励。 [V1.1 复现手册](reports/37.2-hsrl-score.md) · [v4 长训准备](reports/37.2-firestone-v4-readiness.md)

## 日常同步与作业恢复

- NUS 的 `origin` 指向 HSRL 发布仓库，`upstream` 保留 AutoTavern 源。检查双方提交后以普通快进推送同步代码。Windows 需要实机验证时检出对应版本，并单独构建其原生扩展。
- 作业按固定检出和解释器运行。标准 GPU 分区时限为 3 小时，实际排队由调度器决定。九小时工作流按三段提交，Slurm 负责依赖和终评，连接断开后仍继续。
- 断点恢复打开对应分支的原子检查点。先读 `sacct`、训练日志和 `events.jsonl`，区分调度时间、程序退出、数值保护及引擎非法终局。确认冻结配置与断点一致后再续训。
- 当前调度与恢复见[自主研发手册](AUTONOMY.md)，研究记录见[文档索引](README.md)。[九小时运行手册](OVERNIGHT.md)仅复现 37.0.3。
