# 37.2.2 原盘分级工具

本目录是 [Direct v1](../../../docs/reports/37.2.2-direct-v1.md) 的构建与验收代码。需要 NUS 的私有真人数据、解析器及冻结依赖。公开仓库不单独提供原数据或可训练的完整包。所有计算在 Slurm 计算节点运行，切勿在已有登记目录内重建。

在一个新的空目录工作。设 X 为新目录绝对路径，F 为审计根下的 37.2.2-combat-fidelity，W 为 37.2.2-human-40909。冻结解析器 parse_all_human_rich.py、parse_combat.py 和 bank_lib_v2.py 都在 F。依赖摘要、两组来源及各库摘要见[登记](../../../deploy/37.2.2-direct-v1.json)。要重现这一次的抽样，请复用冻结 feed.json、fresh/ 和 raw.gz，在线列表会更新。

1. 仅在更新样本时，从 Firestone 的 bgs-perfect-games.json 另存 feed.json。fetch.py 下载缺失的统计，parse.py 以原局去重并沿用原始来源分组。原有分组以外的记录只进 fresh。检查新 feed 的版本与日期，不能根据上传日期认定服务器热修状态。
2. duel.rs 作为独立 Rust 2024 程序链接冻结 taverngym、serde 和 serde_json 的 release rlib。输出为 X/duel。对应 NUS 根下 compile.sh。每行输入依次是左右索引、回合、种子、交手次数、大厅掩码。输出为胜、负、平、对方召唤数、受伤和造成伤害。交手次数减前三项之和即截断数。重建若更换引擎要复验模拟口径。
3. 分开运行 python bank2.py train 和 python bank2.py holdout，各用 16 核。输出 v2/{train,holdout}/{base,plus,stretch}.jsonl 及 stats.json。两个进程各自独占输出子目录。保存各回合实际权重、来源映射所需的 raw.gz、工具和 SHA256。不可只改头部范围伪造分档。
4. 运行 supply.py 检查每种大厅能否提供八个满足上一轮最高等级的不同来源。用 X/tier/runtime 对应的 wheel 运行 testtier.py，核对来源、种族、等级、确定性和长局。X/tier 是源代码根。旧 100 回合库与新 16 回合库分别走各自路径。
5. 通过 tools/migrate_direct.py 把完整父本写到新文件，禁止覆盖原件。评测用独立 holdout、固定种子、CPU BF16。exposure.py 接受 X/eval 下的面板子目录名，使用该目录的 panel 和 X/base/pools/holdout.jsonl。只处理实际遇到且能按席位直接对应的盘面。要求同一批的 paired_lobby.py 位于 X/eval，输出 direct-exposure.json。重放时保留截断计数。
6. 确认所有产物后冻结。用 python manifest.py v2 bound-base/pools 绑定逐回合供体编号，训练器从该清单验证供体、训练和评测种子互斥。NUS 的 bound.sh、bindstage.py 和 bindstage.sh 保存了本次装配方式。训练与短测目录分开，核对 static.sha256、inputs.sha256、continuation.sha256 和 start.sha256，复核短测健康报告后再决定是否正式提交。
