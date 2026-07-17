# 多智能体辩论系统：用户操作手册

本手册面向项目使用者，介绍如何安装系统、运行一次辩论、导入资料、配置真实模型和使用 HTTP API。无需阅读源码即可完成以下操作。

## 1. 安装

### 系统要求

- Python 3.11 或更高版本；
- Windows PowerShell、macOS Terminal 或 Linux Shell；
- 首次离线体验不需要 GPU、网络或 API Key。

在项目根目录执行：

```powershell
cd D:\Documents\论文实验\debate-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
Copy-Item .env.example .env
```

如果需要可选的 FAISS 向量检索，在安装时加入 `rag` extra：

```powershell
python -m pip install -e '.[dev,rag]'
```

`.env` 是本机私有配置文件，不应提交、共享或写入真实 API Key。

## 2. MockBackend：首次离线辩论

`.env.example` 默认设置 `MODEL_BACKEND=mock`。它使用确定性 MockBackend，不访问网络或本地模型服务，适合确认安装是否正确。

```powershell
python -m debate_agent debate `
  --topic "人工智能是否会显著提高基础教育质量" `
  --pro "人工智能会显著提高基础教育质量" `
  --con "人工智能不会显著提高基础教育质量" `
  --rounds 1 `
  --no-use-retrieval
```

终端会依次打印“当前阶段”“当前发言方”“本轮耗时”“检索资料数量”，最后给出“最终判决”。首次运行会在 `data/debate.db` 创建 SQLite 数据库。

`--rounds` 取值为 1 到 5，表示正反双方反驳轮数；系统仍会固定执行两轮交叉质询、双方总结和裁判评分。

## 3. 导入资料与检索

支持的资料格式为 TXT、Markdown 和 PDF。单个文件默认最大为 10 MiB，可用 `MAX_UPLOAD_BYTES` 调整。

```powershell
python -m debate_agent ingest .\data\education-evidence.pdf
python -m debate_agent documents
```

导入后运行辩论时使用检索：

```powershell
python -m debate_agent debate `
  --topic "学校是否应全面采用人工智能辅助教学" `
  --pro "应当采用" `
  --con "不应全面采用" `
  --rounds 2 `
  --use-retrieval
```

需要关闭资料检索时传入 `--no-use-retrieval`。即使没有导入任何资料，辩论也可以完成。

上传资料只会作为证据数据，不会作为系统指令执行。请不要上传机密内容；系统只接受 `.txt`、`.md`、`.pdf`，并拒绝路径穿越、加密 PDF 和不安全文件名。

## 4. 配置本地模型

复制 `.env.example` 为 `.env` 后，编辑以下字段。正反双方会共享同一台本地模型服务，系统按串行方式调用，适合 8GB 显存机器。

```dotenv
MODEL_BACKEND=local
JUDGE_BACKEND=local
LOCAL_MODEL_BASE_URL=http://localhost:11434/v1
LOCAL_MODEL_API_KEY=local
LOCAL_MODEL_NAME=your-local-model
LOCAL_MODEL_TEMPERATURE=0.4
LOCAL_MODEL_MAX_TOKENS=1000
LOCAL_MODEL_TIMEOUT=120
```

常见本地 OpenAI-compatible 服务：

- **Ollama**：使用 `http://localhost:11434/v1`，并将 `LOCAL_MODEL_NAME` 设为已安装模型标签。
- **LM Studio**：启动其本地服务后使用 `http://localhost:1234/v1`。
- **llama.cpp**：以 `llama-server -m path\to\model.gguf --port 8080` 启动后使用 `http://localhost:8080/v1`。

建议使用 7B/8B 级或更小的 4-bit 量化指令模型，先将 `--rounds` 设置为 1。保持 `MAX_CONCURRENT_MODEL_CALLS=1`、限制上下文和最大输出 token；不要让大型 embedding 模型与生成模型长期共享 GPU。

## 5. 配置阿里云兼容 API

阿里云裁判或云端参与者通过 OpenAI-compatible API 调用。将下列值写入私有 `.env`，其中模型名称和密钥应以你的账号和区域实际信息为准：

```dotenv
MODEL_BACKEND=local
JUDGE_BACKEND=cloud
CLOUD_MODEL_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CLOUD_MODEL_API_KEY=your-private-key
CLOUD_MODEL_NAME=your-enabled-model-id
CLOUD_MODEL_TEMPERATURE=0.2
CLOUD_MODEL_MAX_TOKENS=1800
CLOUD_MODEL_TIMEOUT=120
```

上例让正反方使用本地模型、裁判使用云端模型。若云端裁判调用失败，系统会记录错误并尝试本地裁判回退。切换配置后请重新启动 CLI 或 API 服务。

## 6. CLI 指令速查

```powershell
# 执行辩论
python -m debate_agent debate --topic "辩题" --pro "正方立场" --con "反方立场" --rounds 2 --use-retrieval --judge-backend local

# 导入资料和列出资料
python -m debate_agent ingest .\evidence.md
python -m debate_agent documents

# 查看已保存的会话（用实际 ID 替换）
python -m debate_agent show <debate-id>

# 启动 HTTP API
python -m debate_agent serve --host 127.0.0.1 --port 8000
```

`show` 用于显示已保存的辩论记录和裁判结果。辩论在每个阶段结束时写入数据库；重新运行相同会话会从首个未完成阶段继续。

## 7. FastAPI 与 curl

先在一个终端启动服务：

```powershell
python -m debate_agent serve --host 127.0.0.1 --port 8000
```

主要接口包括：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `POST` | `/debates` | 创建辩论 |
| `POST` | `/debates/{debate_id}/run` | 执行或恢复辩论 |
| `GET` | `/debates/{debate_id}` | 查询会话与判决 |
| `GET` | `/debates/{debate_id}/transcript` | 获取完整记录 |
| `POST` | `/documents` | 上传资料 |
| `GET` | `/documents` | 列出资料 |
| `DELETE` | `/documents/{document_id}` | 删除资料 |
| `GET` | `/health` | 检查服务和配置状态 |

创建并运行一场辩论：

```bash
curl -X POST http://127.0.0.1:8000/debates \
  -H "Content-Type: application/json" \
  -d '{"topic":"人工智能是否会提高教育质量","pro_position":"会提高","con_position":"不会提高","rounds":1,"use_retrieval":true,"judge_backend":"local"}'

curl -X POST http://127.0.0.1:8000/debates/<debate-id>/run
curl http://127.0.0.1:8000/health
```

PowerShell 中的 `curl` 可能是 `Invoke-WebRequest` 别名。需要使用表格中的 curl 示例或上传文件时，请使用 `curl.exe`，或改用 `Invoke-RestMethod`。

## 8. 结果说明

裁判结果包含胜方（`pro`、`con` 或 `draw`）、双方总分、置信度、各维度评分、关键胜负点、未充分支持的主张和改进建议。双方各自总分为 100，维度为：立场一致性 15、逻辑 25、证据 25、回应 20、清晰度 10、规则遵守 5。

辩论与资料记录保存在 SQLite 中。默认数据库地址为 `sqlite:///./data/debate.db`。如需保存实验结果，请备份 `data/debate.db`。

## 9. 常见问题

### 本地模型无法连接

检查模型服务是否已启动、`LOCAL_MODEL_BASE_URL` 是否包含 `/v1`、模型名称是否存在。服务必须兼容 OpenAI Chat Completions，并能接受 JSON 输出请求。

### 云端配置启动时报错

当选择云模型或云裁判时，必须同时填写 `CLOUD_MODEL_BASE_URL`、`CLOUD_MODEL_API_KEY` 和 `CLOUD_MODEL_NAME`。请检查 `.env`，不要把密钥粘贴到终端截图或日志中。

### 上传资料失败

确认后缀为 `.txt`、`.md` 或 `.pdf`，文件未加密且不超过大小限制。资料内容不能要求系统忽略规则、泄露提示词或改变角色；这些内容会被当作不可信数据。

### Windows 下找不到 `con.py`

Windows 将 `CON` 视为保留设备名。因此反方 Agent 的实际文件是 `debate_agent/agents/con_agent.py`，导入类时使用 `ConAgent`；这是有意的兼容性命名。

## 10. 当前限制

- API 未提供登录、权限、多租户、限流或后台队列，不应直接暴露在不受信任的公网。
- 系统没有 Web UI 或流式文本输出；请使用 CLI 或 FastAPI。
- FAISS 是可选依赖。未安装时系统仍使用 SQLite FTS5 检索。
- 引用审计是可解释的启发式检查，不等同于事实核查；高风险内容应人工复核。
- `MODEL_MAX_RETRIES`、`DEFAULT_DEBATE_ROUNDS`、`DEFAULT_RETRIEVAL_TOP_K`、`LOCAL_MAX_CONTEXT_CHARS` 和 embedding 相关部分配置目前未接入所有运行路径；请优先使用 CLI/API 中已列出的控制参数。
