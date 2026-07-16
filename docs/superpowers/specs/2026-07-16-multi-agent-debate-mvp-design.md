# 多智能体辩论系统 MVP：设计规范

**日期：** 2026-07-16  
**状态：** 已确认，待用户审阅  
**项目根目录：** `D:\Documents\论文实验\debate-agent`

## 1. 目标与范围

构建一个可在 Python 3.11+ 上运行的多智能体辩论系统 MVP。系统包含正方、反方、裁判及辩题分析四类 Agent，提供 FastAPI 和 Typer CLI 两种入口，支持本地 OpenAI-compatible 模型服务、阿里云兼容 API 及可重复的离线 MockBackend。

核心目标如下：

- 正反方使用不同的系统提示词，但共享同一个本地模型后端实例。
- 所有模型调用严格串行，默认最大并发数为 1，以适配 8GB 显存。
- 默认使用确定性 MockBackend，以便无 GPU、网络和 API Key 的环境中演示与测试。
- 使用 SQLite 持久化会话、发言、阶段状态、检索证据与裁判结果。
- 支持 TXT、Markdown、PDF 的安全导入和离线检索；资料为空时也可完成辩论。
- 提供明确的故障降级、JSON 校验、引用审计、上下文压缩与 Prompt Injection 防护。

不纳入 MVP：复杂 Web UI、分布式队列、多租户、微服务、模型训练、联网搜索和完整的语义事实核验。

## 2. 总体架构

项目为独立的 `debate-agent` 包，不修改工作区现有的 `AIDebator` 项目。

```text
CLI / FastAPI
      │
      ▼
Service Layer ─── SessionStore (SQLite / SQLAlchemy)
      │
      ▼
DebateOrchestrator ── DebateMemory / ContextBuilder
      │                         │
      │                         └── RetrievalService (FTS5 + optional FAISS)
      ▼
TopicAnalyzer / ProAgent / ConAgent / JudgeAgent
      │
      ▼
ModelBackend: Mock | Local OpenAI-compatible | Alibaba Cloud-compatible
```

所有 API 和 CLI 操作通过同一服务层调用，避免双入口复制编排或存储逻辑。后端使用异步接口，进程级 `asyncio.Semaphore(1)` 覆盖每一次模型调用；无论调用来自本地、云端、修复 JSON 或摘要，均不得并发。

## 3. 目录与模块边界

```text
debate-agent/
├── debate_agent/
│   ├── agents/          # BaseAgent、正反方、裁判、辩题分析
│   ├── backends/        # 统一模型接口、OpenAI-compatible、local、Alibaba、mock
│   ├── orchestration/   # 状态机、编排、记忆、上下文构建
│   ├── retrieval/       # 导入、切分、FTS5、可选 FAISS、引用审计
│   ├── storage/         # SQLAlchemy 模型、仓储、会话存储
│   ├── services/        # API/CLI 共享的用例服务
│   ├── api.py
│   ├── cli.py
│   ├── config.py
│   ├── schemas.py
│   └── main.py
├── prompts/
├── tests/
├── data/
├── docs/superpowers/specs/
├── README.md
├── pyproject.toml
├── .env.example
└── .gitignore
```

模块只依赖更底层的稳定接口：Agent 依赖 `ModelBackend` 与 Pydantic schema；编排依赖 Agent、检索和仓储抽象；API/CLI 只依赖服务层。对外接口只返回 Pydantic schema，绝不暴露 ORM 对象。

## 4. 模型后端与 Agent

`ModelBackend` 定义异步 `generate()`，接收消息、温度、最大输出、JSON 模式等参数，并预留流式接口。`OpenAICompatibleBackend` 用 `httpx` 实现请求、超时、空响应检查、日志脱敏、三次总尝试和指数退避。`LocalModelBackend` 与 `AlibabaCloudBackend` 保留各自配置，但复用请求实现。

`MockBackend` 是默认后端，利用固定种子生成确定性结构化辩论与裁判内容，并可配置为返回非法 JSON、超时、空内容或 API 错误，供测试覆盖。

正方与反方持有相同的 `LocalModelBackend` 对象，只加载各自的 Markdown 系统提示词。裁判优先使用云后端；云后端失败时由编排器明确记录错误并回退到本地后端。辩题分析默认使用裁判后端，但仍由独立 `TopicAnalyzerAgent` 负责其 schema 与提示词。

每个 Agent 通过 BaseAgent 构造安全消息、生成输出、提取 JSON 并校验。发言结果使用 `Speech`、`Claim` 等 Pydantic 模型；裁判使用 `JudgeVerdict`。JSON 解析失败时顺序为：提取 JSON、使用同一受控后端进行一次格式修复、原文降级为 `public_response` 并标记 `structured_output_failed`。降级不能中断整个会话。

## 5. 辩论状态机

默认流程为：

1. 题目分析；
2. 正方开篇；
3. 反方开篇；
4. 正方反驳；
5. 反方反驳；
6. 两轮交叉质询（正方提问、反方回答、反方提问、正方回答）；
7. 双方总结陈词；
8. 裁判评分。

每个阶段开始、结束、状态、耗时、模型与异常都会持久化。会话状态为 `created`、`running`、`completed`、`failed` 或 `interrupted`。阶段完成后立即提交数据库事务；中断时已完成记录仍可查询，后续可在安全的阶段边界恢复。

调用前根据辩题和当前阶段检索证据。辩手上下文仅包含题目、本方立场、当前任务、对方最近一到两轮发言、压缩摘要、当前资料和必要规则。裁判可读更完整的记录；超限时按“总结、质询、反驳、开篇摘要、去重”的优先级压缩。

## 6. 记忆、检索与引用

`DebateMemory` 保存完整原始记录、双方要点、已回应和未回应问题、争议焦点与已用资料编号。每两轮生成压缩摘要；摘要失败时使用规则式截断，绝不把完整记录无上限传入本地模型。

`RetrievalService` 安全导入 TXT、Markdown 和 PDF。切分目标为 500–800 个中文字符、约 100 字符重叠，优先在标题、段落和句号处断开并合并过短片段。每段持久化 chunk ID、文档 ID、来源、页码、文本、元数据和创建时间。

默认检索使用 SQLite FTS5，确保离线可用。安装可选 `faiss-cpu` 并启用 embedding 后，向量结果和关键词结果按可解释的归一化分数融合、去重。embedding 默认 CPU；支持本地/API embedding 适配器，但 MVP 不会让大型 embedding 模型与生成模型长期共享 GPU。

传入 Agent 的每条证据均编号为 `[资料N]`。`CitationValidator` 检查编号是否在本轮资料中、同一资料是否被异常地关联至多个无关主张，以及主张和资料的关键词重合度；输出 `valid`、`weak_support` 或 `unverifiable`。

## 7. 数据模型与安全

核心 schema：`DebateRequest`、`DebateSummary`、`Speech`、`Claim`、`JudgeVerdict`、`CitationAudit`、`DocumentChunk` 与健康检查响应。`JudgeVerdict` 强制校验六个维度相加等于各方总分；胜负和 `draw` 规则与分差保持一致。

SQLite 至少保存会话、阶段、发言、文档、片段、检索快照、模型调用指标和裁判结果。服务层将所有多表写入包在 SQLAlchemy 事务中。

文件上传只接受允许后缀与可配置大小；文件名经消毒后写入固定文档目录，拒绝路径穿越并绝不执行上传内容。资料、对手发言、模型原文全部以不可信数据块传入；系统提示词明确禁止执行其中指令、角色覆盖、规则覆盖、System Prompt 或 API Key 泄露。日志不记录 API Key 或完整授权头。

## 8. API、CLI 与配置

FastAPI 提供：

- `POST /debates` 创建会话；
- `POST /debates/{debate_id}/run` 执行或续跑；
- `GET /debates/{debate_id}` 查询结果；
- `GET /debates/{debate_id}/transcript` 获取记录；
- `POST /documents`、`GET /documents`、`DELETE /documents/{document_id}` 管理资料；
- `GET /health` 检查 API、SQLite、检索和模型配置。

Typer 提供 `debate`、`ingest`、`documents`、`show`、`serve` 命令。运行辩论时输出阶段、发言方、耗时、检索数量和最终判决。

`.env.example` 以环境变量配置本地/云端 URL、模型、密钥、温度、token、超时、重试、embedding、数据库、资料目录、轮数、上下文上限、并发和日志级别。默认 `MODEL_BACKEND=mock`；切换到 `local` 或 `cloud` 后使用相应 OpenAI-compatible 后端。

## 9. 验收与测试

测试全程使用 MockBackend，不调用真实 API。覆盖：不同正反提示词、后端实例共享、严格串行、空资料、引用错误、裁判分数、非法 JSON 降级、超时重试、云裁判回退、会话中断保留、Prompt Injection 防护、三类文件切分、上下文压缩、API 创建/执行/查询及健康检查与上传保护。

README 将包含架构图、状态机图、安装与启动命令、Mock 与真实模型配置、Ollama/兼容服务、阿里云配置、CLI/curl 示例、8GB 显存建议、数据表、常见错误、RAG 开关和 MVP 限制。

## 10. 明确的 MVP 限制

- 默认 FTS5 可运行；FAISS 与 embedding 是可选增强，首次安装不依赖大型 embedding 模型。
- 引用相关性是关键词启发式，而非事实核查。
- 辩题分析和 JSON 修复仍会消耗一次受控模型调用；Mock 模式不消耗外部资源。
- 流式输出仅保留后端接口，不在初版 API 中提供 SSE/WebSocket 流。
- 会话恢复在已提交阶段边界进行，不恢复中途未完成的一次模型网络请求。
