# Shopping Agent

AI 驱动的购物助手，基于 AgentScope 框架 + 阿里云百炼大模型，支持商品搜索、比价、下单、长期记忆与全链路可观测。

---

## 快速开始

### 1. 环境要求

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/)（依赖管理）

### 2. 安装依赖

```bash
uv sync
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的密钥：

```bash
# 阿里云百炼（OpenAI 兼容接口）
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_API_KEY=sk-xxx
LLM_MODEL=qwen-max

# Langfuse（可选，用于全链路观测）
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_PUBLIC_KEY=pk-lf-xxx
LANGFUSE_SECRET_KEY=sk-lf-xxx
```

> 不配置 Langfuse 也能跑，tracing 会降级为 Console 输出。

### 4. 启动后端

```bash
uv run python -m uvicorn app.presentation.server:app --host 127.0.0.1 --port 8010
```

### 5. 打开浏览器

```
http://127.0.0.1:8010/
```

### 6. 跑评测（可选）

```bash
# 快速冒烟（6 场景 × 1 次，约 1 分钟）
uv run python eval/run_harness.py run --profile smoke

# 完整评测（30 场景 × 3 次，约 10 分钟）
uv run python eval/run_harness.py run --profile release
```

---

## 架构

```
my-agent/
├── app/
│   ├── presentation/          ← HTTP 接口层
│   │   ├── server.py          ← FastAPI 入口（端口 8010）
│   │   └── static/index.html  ← 前端页面
│   │
│   ├── application/           ← 用例编排层
│   │   ├── agent.py           ← 主 Agent（ShopAgent）
│   │   ├── sub_agents.py      ← 子 Agent（SearchAgent / TradeAgent）
│   │   ├── dispatch_tools.py  ← 派发工具（主 Agent 调子 Agent）
│   │   ├── permissions.py     ← 权限系统（只读放行 / 写操作确认）
│   │   └── harness/
│   │       └── loop_detector.py  ← 循环不收敛检测
│   │
│   ├── domain/                ← 领域模型层
│   │   ├── catalog.py         ← 商品库（100 个商品 + SKU）
│   │   ├── catalog_data.json  ← 商品数据
│   │   ├── tools.py           ← 业务工具（搜索 / 下单 / 偏好记忆）
│   │   ├── preferences.py     ← 偏好领域模型（含黑名单）
│   │   ├── preference_filter.py  ← 偏好硬过滤器
│   │   └── ports/             ← 抽象接口（DDD 依赖倒置）
│   │       ├── product_repository.py
│   │       └── retrieval_ports.py
│   │
│   └── infrastructure/        ← 基础设施层
│       ├── vector_store.py     ← Qdrant 向量库
│       ├── bm25_store.py       ← BM25 关键词索引
│       ├── rerank.py           ← 百炼 rerank 重排序
│       ├── query_rewrite.py     ← 查询改写（LLM）
│       ├── embedding.py        ← 文本向量（百炼 embedding）
│       ├── context_compaction.py  ← 两阶段上下文压缩
│       ├── session_store.py    ← 会话持久化（SQLite）
│       ├── context_evidence.py ← 上下文冷证据
│       ├── tracing.py         ← OpenTelemetry tracing
│       ├── langfuse_config.py  ← Langfuse 配置
│       ├── resilience.py       ← 工具熔断（CircuitBreaker）
│       └── json_product_repository.py  ← JSON 商品仓库实现
│
├── eval/                      ← 评测体系
│   ├── cases.json             ← 30 个评测场景
│   ├── suite.json            ← 评测配置（4 种档位）
│   ├── run_harness.py         ← 评测入口
│   ├── harness_metrics.py      ← 评测指标（Recall / MRR / NDCG）
│   ├── harness_report.py     ← HTML 报告生成
│   └── quantitative_eval.py   ← 量化数据（多 Agent vs 单 Agent）
│
└── pyproject.toml             ← 依赖管理（uv）
```

### 核心设计

**多 Agent 架构**：主 Agent（ShopAgent）持有全部业务工具，简单任务自己干，复杂任务派发给子 Agent（SearchAgent / TradeAgent），实现上下文隔离。

**RAG 混合召回**：查询改写 → 向量召回（Qdrant）+ 关键词召回（BM25）→ 合并去重 → rerank 重排序 → 硬过滤。

**两阶段上下文压缩**：旧工具正文归档到 SQLite，LLM 摘要剩余历史，实测 10+ 轮对话 token 降低 75.6%。

**HITL 下单确认**：写操作（create_order）触发 RequireUserConfirmEvent，前端弹确认卡片，用户确认后才执行。

---

## 前端页面

前端是单 HTML 文件，原生 HTML / CSS / JS，无需构建。

![前端截图](docs/screenshot.png)

### 布局

- **左侧边栏**：Logo + 导航（购物助手 / 收藏 / 订单 / 偏好）
- **主对话区**：消息气泡（用户右蓝、AI 左灰）+ 商品卡网格 + 思考过程折叠
- **输入区**：圆角胶囊输入框 + 3 个快捷提问按钮

### 功能

- 对话流式输出（SSE）
- 商品卡自动渲染（网格布局）
- 思考过程折叠（🤔 灰色块）
- 工具调用显示（🔧 蓝色代码块）
- 下单确认卡片（黄色警告 + 大按钮）
- 会话持久化（刷新后历史消息还在）

---

## 实测数据

| 指标 | 数值 |
|---|---|
| 混合召回 vs 纯向量 Recall@3 提升 | 62% |
| 上下文压缩 token 降幅 | 75.6% |
| 黑名单命中率 | 100% |
| Prompt cache 命中率 | 34% |
| Rerank 延迟开销 | 410ms |

---

## License

MIT
