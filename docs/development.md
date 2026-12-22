# 构建与测试

## Rust

从仓库根目录运行。rustup 会读取 [工具链版本](../rust-toolchain.toml)。Windows 使用 MSVC 工具链时需要对应的 C++ 构建工具。

```sh
cargo fmt --all -- --check
cargo test --locked -p taverngym --lib
cargo test --locked --release
```

仅运行模拟器时可直接使用 [CPU 基准](../benchmarks/README.md)。独立游戏不需要下载训练数据。

## Python

建议使用独立的 Python 3.10+ 虚拟环境。以下命令会编译本地扩展并安装测试依赖。PyTorch 请按运行环境选择合适的发行版。

```sh
python -m pip install -e ".[test]"
python -m pip install torch pillow opencv-python-headless
python -c "import taverngym as tg; print(tg.server_rules_version(), tg.build_info()); assert tg.build_is_current()"
python -m pytest -q
```

在可编辑安装下，`build_is_current()` 会核对本地 Rust 源码和卡表。源码或卡表更新后需重新编译。普通 wheel 安装可能不含源码，此时返回值可以为 None。部署包拥有独立的引擎指纹和权重契约，不能用开发版扩展覆盖。

## 数据边界

| 路径 | 用途 |
| --- | --- |
| `runs/` | 本机日志、调试、发布包和运行结果 |
| `outputs/` | 本地分析导出物 |
| `artifacts/` | 计算集群的权重、冻结源码、数据集和实验回执 |
| `target/` | Rust 构建产物，研究工作站还可能保留冻结工作树 |

上述路径均不提交。复现实验时先核对原始提交、运行配置、种子、引擎指纹与权重。常规开发无需加载历史发布登记。
