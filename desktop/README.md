# Windows 桌面端

| 入口 | 用途 |
| --- | --- |
| [HSRL-Play.cmd](HSRL-Play.cmd) | 本地练习场 |
| [HSRL-Live.cmd](HSRL-Live.cmd) | 已配置推理包的工作站入口 |
| [release_deployment.py](release_deployment.py) | 校验本机发布包、引擎与模型契约 |

桌面应用需要本机配置，公开源码不附带模型和原始对局。从仓库根目录执行 `desktop\HSRL-Live.cmd --check` 可以检查已安装的环境。实机输入需由操作者明确启动。研究基准和单元测试均不依赖启动游戏。

`legacy_client/` 负责读取历史协议与兼容旧版回执。版本化的字段名用于匹配已有记录。部署包放在 `runs/deployment/`，实机记录放在 `runs/live/`。
