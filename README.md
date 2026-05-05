<h1 align="center">RepoContext</h1>

<p align="center">
  <b>极速本地代码库智能上下文打包工具，专为大模型辅助编程而生。</b>
</p>

<p align="center">
  <a href="https://github.com/Wayne-Lee-cs/repo-ctx/stargazers"><img src="https://img.shields.io/github/stars/Wayne-Lee-cs/repo-ctx?style=social" alt="Stars"></a>
  <a href="https://github.com/Wayne-Lee-cs/repo-ctx/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <a href="https://github.com/Wayne-Lee-cs/repo-ctx/actions"><img src="https://github.com/Wayne-Lee-cs/repo-ctx/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

---

## 为什么需要 RepoContext？

在使用 ChatGPT / Claude 等大模型辅助编程时，你是否遇到过：

- 手动复制粘贴几十个文件，极度低效
- 大模型被 `.git`、`node_modules` 等无关内容污染上下文，输出质量下降
- 不知道复制的代码消耗了多少 Token，白白浪费 API 额度

**RepoContext** 能快速扫描整个项目，智能过滤无关文件，按相关性排序代码片段，并在 Token 预算内输出结构化的上下文文件，直接喂给大模型。

## 核心特性

| 特性 | 说明 |
|------|------|
| **智能过滤** | 自动解析 `.gitignore`，跳过隐藏文件、二进制文件、`node_modules` 等 |
| **AST 感知分块** | Python 按 `def`/`class` 切分；JS/TS/Go/Java/Rust 基于 tree-sitter 提取结构 |
| **双模式排序** | `heuristic`（规则评分，默认）和 `semantic`（本地向量余弦相似度） |
| **Token 精准控制** | 基于 tiktoken 实时估算，可配置上限，防止超出模型上下文窗口 |
| **符号级线索** | 代码块携带函数/类名，提升 query 命中质量和可解释性 |
| **冗余抑制** | 自动跳过高重叠代码块，同符号冲突保留高优先级版本 |
| **多语言支持** | Python、JavaScript、TypeScript、Go、Java、Rust 的结构感知切块 |
| **单文件分发** | 可编译为独立可执行文件，无需 Python 环境即可运行 |

## 安装

### pip 安装（推荐）

```bash
# 核心功能
pip install -e .

# 启用语义检索（本地向量排序）
pip install -e ".[semantic]"

# 启用多语言 AST 分块（JS/TS/Go/Java/Rust）
pip install -e ".[parsers]"

# 全部功能 + 开发工具
pip install -e ".[semantic,parsers,dev]"
```

### 从源码安装

```bash
git clone https://github.com/Wayne-Lee-cs/repo-ctx.git
cd repo-ctx
pip install -e .
```

### 单文件二进制（无需 Python）

从 [Releases](https://github.com/Wayne-Lee-cs/repo-ctx/releases) 下载对应平台的可执行文件，或自行构建：

```bash
python build.py
# 输出：dist/repo-ctx.exe (Windows) / dist/repo-ctx (Linux/macOS)
```

## 快速开始

```bash
# 基础用法：扫描当前目录，输出到 context.txt
repo-ctx pack . -o context.txt

# 按关键词排序，优先保留相关代码
repo-ctx pack . -o context.txt --query "auth login"

# 启用本地语义检索（需安装 semantic 依赖）
repo-ctx pack . -o context.txt --query "auth login" --ranking-mode semantic

# 限制 Token 上限
repo-ctx pack . -o context.txt --max-tokens 64000

# 包含隐藏文件
repo-ctx pack . -o context.txt --include-hidden

# 调整代码块大小和重叠
repo-ctx pack . -o context.txt --chunk-lines 60 --chunk-overlap-lines 16
```

开发模式下可直接运行：

```bash
python main.py pack . -o context.txt
```

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `path` | `.` | 目标代码库路径 |
| `-o, --output` | `context.txt` | 输出文件路径 |
| `-q, --query` | - | 查询关键词，按相关性排序 |
| `--ranking-mode` | `heuristic` | 排序模式：`heuristic`（规则）或 `semantic`（向量） |
| `-m, --max-tokens` | `128000` | 最大 Token 限制 |
| `--include-hidden` | `false` | 包含隐藏文件和目录 |
| `--max-file-kb` | `512` | 单文件读取大小上限（KB） |
| `--chunk-lines` | `80` | 单个代码块的最大行数 |
| `--chunk-overlap-lines` | `12` | 相邻代码块之间的重叠行数 |

### Benchmark 命令

```bash
repo-ctx benchmark . --query "auth login" --runs 5 --report-output report.md
```

运行 N 次 pack 流程，输出平均耗时、Token 利用率、截断率等指标的 Markdown 报告。

## 输出格式

```
# RepoContext
> Query: auth login
> [INFO] 已启用本地语义检索...

## Pack Summary
- Packed files: 23
- Packed chunks: 45
- Estimated tokens: 45,000 / 128,000
- Token utilization: 35.16%
- Truncated: No

## Chunk Index
- src/auth.py [definition] L1-L45 (~320 tokens) > def login()
- src/auth.py [definition] L47-L89 (~280 tokens) > def logout()
- src/models.py [definition] L1-L120 (~450 tokens) > class User
...

## src/auth.py
### Chunk 1 [definition] (L1-L45, ~320 tokens)
> summary: def login()
​```python
def login(username, password):
    ...
​```
```

## 架构

```
discover files → rank candidates → read & chunk → rank chunks → assemble output
     │                │                │              │              │
  ignore.py       ranker.py        reader.py      ranker.py    assembler.py
  discovery.py                     chunker.py                   (token budget,
                                    parsers.py                   symbol conflict,
                                                                 redundancy)
```

## 可选依赖说明

| 依赖组 | 包 | 用途 | 安装 |
|--------|-----|------|------|
| 核心 | `pathspec`, `rich`, `tiktoken` | 文件过滤、终端 UI、Token 计数 | 默认安装 |
| `[semantic]` | `sentence-transformers` | 本地向量语义检索 | `pip install repo-ctx[semantic]` |
| `[parsers]` | `tree-sitter` + 5 个语言包 | JS/TS/Go/Java/Rust AST 分块 | `pip install repo-ctx[parsers]` |
| `[dev]` | `pytest` | 测试 | `pip install repo-ctx[dev]` |

未安装可选依赖时，对应功能会优雅降级：semantic 模式抛出友好提示，非 Python 文件回退到窗口切块。

## 测试

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
```

## Roadmap

- [x] MVP：全量目录扫描与打包
- [x] `.gitignore` 智能过滤 + 默认忽略规则
- [x] 隐藏文件过滤、稳定排序、工程化重构
- [x] 代码块上下文组织 + 启发式排序
- [x] `--ranking-mode` 扩展接口
- [x] **语义检索 (Local RAG)**：`all-MiniLM-L6-v2` 本地向量排序
- [x] **跨语言 AST 分析**：tree-sitter 支持 JS/TS/Go/Java/Rust
- [x] **单文件 Binary 发布**：PyInstaller 编译，无需 Python 环境

## 参与贡献

欢迎提交 Issue 或 Pull Request！

## License

[MIT](LICENSE)
