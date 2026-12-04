# OmniLocal

> **纯本地运行、零外部 API 依赖、跨平台（Windows / macOS Apple Silicon / Linux）的多模态个人知识库与代码语义搜索引擎**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#快速开始)
[![Inference](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%7C%20CoreML%20%7C%20CPU-005CED)](https://onnxruntime.ai/)
[![Storage](https://img.shields.io/badge/Storage-LanceDB%20%2B%20SQLite%20FTS5-orange)](#系统架构)

OmniLocal 专为本地隐私敏感场景与端侧检索工程设计：无需 PyTorch 运行时、无需任何云端 API Key，即可在个人电脑上实现 **代码逻辑语义搜索、PDF 文本与页面画面检索、以及自然语言以文搜图**。

---

## 核心特性

- **多模态深度解析引擎**
  - **代码 AST 切分**：基于 `tree-sitter` 解析 `.py` / `.cpp` / `.cc` / `.h` / `.hpp` / `.ts` / `.tsx` / `.js` / `.jsx`，按函数、类、方法作用域精准切块并提取签名与起止行号；遇到语法错误自动降级为重叠滑动窗口切分，超长函数保留签名二次切分。
  - **PDF 双轨解析**：基于 `PyMuPDF` 同步提取文字层（定位页码）与渲染页面缩略图，支持损坏/加密 PDF 跳过与单页故障隔离。
  - **图像解析**：支持 `.png` / `.jpg` / `.jpeg` / `.webp`，自动验图、EXIF 方向修正与缩略图缓存。
- **双向量空间隔离 + 三路混合召回 + RRF 重排**
  - 文本向量空间（`bge-small-zh-v1.5`）与视觉向量空间（`Chinese-CLIP` / `SigLIP`）物理分表存储于 LanceDB，避免跨空间余弦相似度污染。
  - 检索时融合 **SQLite FTS5 BM25（支持中英文 + 代码驼峰/下划线拆词）**、**文本语义向量**、**图文跨模态向量** 三路结果，通过 **RRF（Reciprocal Rank Fusion）** 统一重排。
- **端侧硬件自动路由与显存保护**
  - 自动探测并路由：`CUDAExecutionProvider`（Windows/Linux NVIDIA GPU）→ `CoreMLExecutionProvider`（macOS Apple Silicon）→ 多核 `CPUExecutionProvider`（自适应物理线程数），驱动异常或静默退化时自动无缝降级。
  - 内置**长度排序动态批处理**与 **OOM 自动批大小减半退避**，推理链路零 PyTorch 依赖。
- **增量索引与双库崩溃一致性**
  - 基于 `mtime + size + SHA-256` 三层差异扫描，未改动文件零重复计算，删除/更新文件自动清理 SQLite、LanceDB 及孤儿缩略图。
  - 采用 **Outbox 日志模式**（`pending_vector_files`）保障 SQLite 与 LanceDB 双写一致性，支持 `Ctrl+C`（`SIGINT` / `SIGTERM` / `SIGBREAK`）边界优雅中断与断点续传。
- **CLI + 零依赖本地 Web 预览面板 + 内置 Benchmark**
  - 提供 `Typer + Rich` 命令行工具与 `FastAPI` 本地单页 Web UI（安全图片代理接口防路径穿越、防符号链接逃逸与强验图校验）。
  - 内置确定性合成数据集与压测套件，精确统计索引吞吐量、RSS/堆内存峰值与 P50/P95/P99 检索延迟。

---

## 系统架构

```mermaid
flowchart TD
    Files["本地多目录文件 (Code / PDF / Image)"] --> Scanner["增量差异扫描 (mtime + size + SHA-256)"]
    Scanner --> Parsers["多模态解析层 (Tree-sitter / PyMuPDF / Pillow)"]
    Parsers --> TextChunks["文本切片 (CODE / PDF_TEXT)"]
    Parsers --> ImageChunks["视觉切片 (IMAGE / PDF_PAGE_IMAGE)"]

    TextChunks --> TextONNX["BGE Text ONNX Engine (动态批处理 + OOM 退避)"]
    ImageChunks --> VisionONNX["CLIP / SigLIP Vision ONNX Engine"]

    TextONNX --> Outbox["SQLite WAL + FTS5 + Outbox 事务提交"]
    VisionONNX --> Outbox
    Outbox --> LanceText["LanceDB: text_vectors"]
    Outbox --> LanceVision["LanceDB: vision_vectors"]

    Query["用户自然语言 / 代码查询"] --> BM25["BM25 全文召回 (SQLite FTS5)"]
    Query --> TextQ["Text Vector 召回"]
    Query --> VisionQ["Vision Text-Tower 召回"]

    BM25 --> RRF["RRF 倒数排序融合重排"]
    TextQ --> RRF
    VisionQ --> RRF
    RRF --> Output["CLI (Rich) / FastAPI 本地 Web UI"]
```

---

## 支持的文件与模态

| 模态标识 | 支持后缀 | 检索能力 | 定位粒度 |
| :--- | :--- | :--- | :--- |
| `code` | `.py`, `.cpp`, `.cc`, `.h`, `.hpp`, `.ts`, `.tsx`, `.js`, `.jsx` | AST 符号/标识符拆词 + 代码逻辑语义搜索 | 文件路径 + 起止行号 |
| `pdf_text` | `.pdf` | 中英文全文关键词 + 语义搜索 | 文件路径 + 页码 |
| `pdf_page_image` | `.pdf` | 自然语言搜索页面图表/PPT 画面 | 文件路径 + 页码 + 页面缩略图 |
| `image` | `.png`, `.jpg`, `.jpeg`, `.webp` | 自然语言以文搜图 | 文件路径 + 图像预览 |

> 默认自动忽略 `.git`、`.venv`、`venv`、`node_modules`、`__pycache__`、`.mypy_cache`、`.pytest_cache`、`dist`、`build` 以及超过 `10 MB` 的单文件（均可在配置中调整）。

---

## 快速开始

### 1. 安装依赖（Python 3.11+）

```bash
git clone https://github.com/congge114/OmniSeek.git
cd OmniSeek
python -m venv .venv

# macOS / Linux 激活虚拟环境
source .venv/bin/activate
# Windows PowerShell 激活虚拟环境
# .\.venv\Scripts\Activate.ps1

# 基础安装（macOS Apple Silicon 自动启用 CoreML，其余平台默认 CPU）
pip install -e .

# 如需运行测试与 Lint
pip install -e ".[dev]"

# Windows / Linux 拥有 NVIDIA GPU 时可选安装 CUDA 加速
pip install -e ".[cuda]"
```

### 2. 准备模型权重（或使用 Mock 模式零模型体验）

#### 方式 A：零模型快速体验（Mock 模式）
无需下载任何权重，直接体验完整解析、增量索引、BM25 关键词检索、Web UI 和压测管线：

```bash
omnilocal index ./src --mock-embeddings
omnilocal search "HybridRetriever" --modality code
omnilocal serve
```

#### 方式 B：真实本地 ONNX 语义检索（完整能力）
将导出/量化后的 ONNX 模型与 `tokenizer.json` 放入 `~/.cache/omnilocal/models/`（可通过 `OMNILOCAL_CACHE_DIR` 自定义）：

```text
~/.cache/omnilocal/models/
├── bge-small-zh-v1.5/
│   ├── model.onnx
│   └── tokenizer.json
└── chinese-clip/               # 若配置 vision_model_family: siglip，目录名改为 siglip/
    ├── vision_model.onnx
    ├── text_model.onnx
    └── tokenizer.json
```

放置完成后直接对任意多个本地目录建索引（自动累加，互不覆盖）：

```bash
omnilocal index ~/Documents/Notes
omnilocal index ~/Projects/MyRepo
```

---

## CLI 命令行说明

```bash
# 1. 增量索引指定目录（支持 Ctrl+C 优雅中断与断点续传）
omnilocal index <target_dir> [--config config.yaml] [--mock-embeddings]

# 2. 混合检索（支持按模态过滤与指定 Top-K）
omnilocal search "<query>" [--top-k 10] [--modality code|pdf_text|pdf_page_image|image]

# 3. 启动本地 FastAPI Web 预览面板（默认 http://127.0.0.1:8765/）
omnilocal serve [--host 127.0.0.1] [--port 8765]

# 4. 查看硬件加速路由、各模态切片统计与缓存磁盘占用
omnilocal status

# 5. 运行内置性能压测并导出 JSON 报告
omnilocal bench [--num-files 200] [--queries 100] [--mock-embeddings] [--output benchmarks/latest_report.json]
```

---

## 本地 Web 面板与 REST API

运行 `omnilocal serve` 后访问 **http://127.0.0.1:8765/**，即可使用零构建依赖的本地检索界面：
- 顶部实时状态栏（索引文件数、切片数、当前硬件 Provider）与**一键中英文（ZH / EN）切换**（无刷新即时翻译，偏好自动持久化）；
- 自然语言搜索 + **全部 / 代码 / PDF / 图像** 一键筛选；
- 代码块行号预览、PDF 页面与图片安全缩略图预览、RRF 总分与各召回通道排名展示。

提供的 HTTP 接口：
- `GET /`：本地检索预览单页
- `GET /api/health`：服务健康状态、激活 Provider 与索引统计
- `POST /api/search`：混合检索接口（`query`、`limit`、`modalities`、`rrf_k`）
- `GET /api/asset?path=<posix_path>`：安全图片预览代理（目录白名单 + 符号链接逃逸校验 + TOCTOU 文件句柄校验 + 强制验图）

---

## 配置项

可通过 `--config my_config.yaml` 或环境变量（前缀 `OMNILOCAL_`）覆盖默认值，参见 [config.default.yaml](config.default.yaml)：

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `cache_dir` | `~/.cache/omnilocal` | 索引库、缩略图与 ONNX 模型根目录（`OMNILOCAL_CACHE_DIR`） |
| `max_file_size_mb` | `10` | 单文件体积上限，超出自动跳过 |
| `fallback_chunk_lines` | `60` | AST 语法错误降级时的滑动窗口行数 |
| `fallback_overlap_lines` | `10` | 降级滑动窗口的重叠行数 |
| `pdf_max_image_dim` | `1024` | PDF 渲染页与缩略图最大长边像素 |
| `embedding_batch_size` | `16` | ONNX 推理批大小上限（OOM 时自动减半） |
| `text_pooling` | `cls` | 文本嵌入池化方式（`cls` / `mean`） |
| `vision_model_family` | `chinese-clip` | 视觉模型族（`chinese-clip` / `siglip`） |

---

## 性能基准测试（Benchmark）

内置压测脚本会生成包含多语言代码、多页 PDF 与 PNG 图像的确定性合成数据集，采集索引吞吐、内存峰值（`psutil` RSS + `tracemalloc`）以及热检索 P50/P95/P99 延迟（目标 `< 50 ms`）：

```bash
omnilocal bench --mock-embeddings --num-files 30 --queries 30
```

| 测试环境 / 模式 | 文件数 | 索引吞吐 | 峰值 RSS / Python 堆 | 检索 P50 | 检索 P99 | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| macOS (Apple Silicon) · Mock Baseline | 30 (45 chunks) | 233.23 files/s | 249.92 MB / 1.09 MB | 2.75 ms | 2.96 ms | **PASS** (`< 50 ms`) |
| macOS (Apple Silicon) · CoreML ONNX | 200 | _待放入权重实测_ | _待实测_ | _待实测_ | _待实测_ | - |
| Windows / Linux · CUDA ONNX | 200 | _待放入权重实测_ | _待实测_ | _待实测_ | _待实测_ | - |

---

## 工程目录结构

```text
omnilocal/
├── pyproject.toml                     # 跨平台依赖锁定与 CLI 入口配置
├── config.default.yaml                # 默认运行配置模板
├── src/omnilocal/
│   ├── config.py                      # pydantic-settings 跨平台配置加载
│   ├── schemas.py                     # 统一数据契约（DocumentChunk / SearchQuery / SearchHit）
│   ├── lifecycle.py                   # 三端一致的信号捕获与优雅退出协调器
│   ├── runtime.py                     # 引擎懒加载、模式校验与生命周期管理
│   ├── cli.py                         # Typer + Rich 命令行入口
│   ├── parsers/                       # CodeParser (Tree-sitter) / PdfParser (PyMuPDF) / ImageParser
│   ├── inference/                     # 硬件路由、ONNX 双塔推理、动态批处理与 OOM 退避
│   ├── storage/                       # SQLite WAL + FTS5 清单、LanceDB 双向量表与 Outbox 增量索引器
│   ├── retrieval/                     # 中英文+代码 FTS5 分词器与三路 RRF 混合检索引擎
│   └── api/                           # FastAPI 服务端与零构建单页预览前端
├── benchmarks/                        # 确定性多模态数据集生成与性能压测脚本
└── tests/                             # 单元测试与跨平台端到端集成测试
```

---

## 开发与测试

```bash
# 运行全部单元测试与集成测试（完全离线，不依赖外部网络）
pytest

# 运行代码风格与静态检查
ruff check .
```
