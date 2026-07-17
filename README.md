# Debate Agent

A persistent, evidence-aware multi-agent debate MVP. Two participants argue
opposing positions, a judge produces a scored verdict, and every executed stage,
retrieval snapshot, and model-call audit record is stored in SQLite.

The default configuration is intentionally offline: `MODEL_BACKEND=mock` runs a
deterministic no-network model, so a fresh checkout is testable without an API
key or a local model server.

> 面向普通使用者的逐步安装、运行和排错说明见[用户操作手册](docs/USER_MANUAL.md)。

## Features

- Durable sequential debates with opening statements, configurable paired
  rebuttals, two cross-examination cycles, closings, and a final judgment.
- Typed Pydantic request/response contracts and structured model-output
  validation.
- Local evidence ingest and hybrid retrieval (SQLite FTS5 plus optional FAISS
  vector search), with citation audit records attached to speech stages.
- Pluggable mock, local OpenAI-compatible, and Alibaba Cloud
  OpenAI-compatible model backends.
- FastAPI endpoints, a Typer CLI, SQLite persistence, and safe model-call
  retries/fallbacks.

## Architecture

```mermaid
flowchart LR
    CLI["Typer CLI"] --> Services["AppContainer / services"]
    API["FastAPI API"] --> Services
    Services --> Orchestrator["DebateOrchestrator"]
    Orchestrator --> Agents["Topic / Pro / Con / Judge agents"]
    Agents --> Backend["Mock or OpenAI-compatible backend"]
    Orchestrator --> Retrieval["Secure ingest + FTS5 / optional FAISS"]
    Retrieval --> Evidence["documents and chunks"]
    Orchestrator --> Store["SQLite"]
    Store --> Tables["debates, stages, speeches, model_calls, verdicts"]
```

The orchestrator commits each completed stage. A later `POST /debates/{id}/run`
or `debate show` can therefore inspect persisted work; rerunning a completed
debate skips already completed stages.

```mermaid
stateDiagram-v2
    [*] --> pending: create debate
    pending --> running: run
    running --> completed: all stages committed
    running --> interrupted: cancellation / explicit interruption
    interrupted --> running: run resumes first uncommitted stage
    running --> failed: unrecoverable stage error
    failed --> running: run retries first uncommitted stage
    completed --> [*]
```

## Quick start

Requires Python 3.11 or newer. In PowerShell:

```powershell
cd D:\Documents\论文实验\debate-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
Copy-Item .env.example .env
python -m debate_agent debate --topic "Should cities add more bike lanes?" --pro "They improve safe transport." --con "They can reduce road capacity." --rounds 1
```

The final command uses the mock backend from `.env.example`, creates
`data/debate.db`, and prints compact progress plus a final verdict. The project
does not send any model request in this mode.

For optional FAISS vector search, install the RAG extra as well:

```powershell
python -m pip install -e '.[dev,rag]'
```

## Deployment on an 8 GB machine

This MVP is deliberately conservative for small machines:

- Use one 3B–4B instruct model quantized around Q4, rather than attempting a
  7B+ model at a long context length. Confirm its RAM/VRAM requirement with the
  model server before production use.
- Keep the local context modest (`MAX_CONTEXT_CHARS=8000` is a sensible starting
  point) and run one app worker. Model generation is process-serialized by
  design; `MAX_CONCURRENT_MODEL_CALLS` is fixed to `1`.
- Start with one debate round and retrieval disabled while sizing the model.
  Raise rounds or document count only after observing memory and latency.
- SQLite and normalized text caches live under `data/`; put that directory on a
  persistent local disk and back up `data/debate.db` if transcripts matter.

The 8 GB guidance is an operating recommendation, not a hardware guarantee:
model quantization, context length, GPU offload, and the selected server control
the actual memory use.

## Model configuration

Copy `.env.example` to the ignored `.env` file. `Settings` reads it at startup;
restart the CLI/API process after changing a model configuration. Never commit a
real `.env` or paste an API key into logs, tickets, or this README.

### Local OpenAI-compatible servers

The local backend sends `POST {LOCAL_MODEL_BASE_URL}/chat/completions` using the
OpenAI Chat Completions request shape. It requires the server to accept
`response_format: {"type": "json_object"}` for structured turns.

Set all of the following for a fully local run, then select the local judge on
the command/API request:

```dotenv
MODEL_BACKEND=local
JUDGE_BACKEND=local
LOCAL_MODEL_BASE_URL=http://localhost:11434/v1
LOCAL_MODEL_API_KEY=local
LOCAL_MODEL_NAME=replace-with-your-server-model-id
LOCAL_MODEL_TEMPERATURE=0.4
LOCAL_MODEL_MAX_TOKENS=1000
LOCAL_MODEL_TIMEOUT=120
```

- **Ollama:** run an OpenAI-compatible server and use
  `http://localhost:11434/v1`; set `LOCAL_MODEL_NAME` to an installed model tag.
  See [Ollama's OpenAI compatibility documentation](https://docs.ollama.com/openai).
- **LM Studio:** load a model, start the server from the Developer tab (or
  `lms server start`), and use `http://localhost:1234/v1`. Use the model
  identifier shown by LM Studio. Its
  [OpenAI-compatible endpoint reference](https://lmstudio.ai/docs/developer/openai-compat)
  documents the endpoint.
- **llama.cpp:** start `llama-server -m path\to\model.gguf --port 8080` and use
  `http://localhost:8080/v1`. Pick a model with an appropriate chat template
  and JSON-output support; see the official
  [llama-server guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

Example local CLI invocation:

```powershell
python -m debate_agent debate --topic "Should public libraries open on Sundays?" --pro "Access improves." --con "Staffing costs increase." --rounds 1 --judge-backend local
```

### Alibaba Cloud OpenAI-compatible setup

The cloud adapter is provider-specific only in configuration; it calls the same
OpenAI-compatible chat-completions API. For China (Beijing), Alibaba Cloud Model
Studio documents this base URL:

```dotenv
MODEL_BACKEND=cloud
JUDGE_BACKEND=cloud
CLOUD_MODEL_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CLOUD_MODEL_API_KEY=<set-this-only-in-your-private-env-or-secret-manager>
CLOUD_MODEL_NAME=<a-model-id-enabled-for-your-account>
CLOUD_MODEL_TEMPERATURE=0.2
CLOUD_MODEL_MAX_TOKENS=1800
CLOUD_MODEL_TIMEOUT=120
```

Use the endpoint and model ID for the region and account you actually selected;
Alibaba publishes the regional
[OpenAI-compatible base URLs](https://www.alibabacloud.com/help/en/model-studio/base-url).
The application fails fast at startup if a selected cloud runtime lacks its
base URL, key, or model name. The placeholder above is deliberately not a
credential.

### Switching models and judges

`MODEL_BACKEND` controls the pro, con, and topic-analysis agents:

- `mock` is offline and deterministic.
- `local` uses the `LOCAL_MODEL_*` values.
- `cloud` uses the `CLOUD_MODEL_*` values.

The per-debate `judge_backend` is `local` or `cloud`; use
`--judge-backend local` / `--judge-backend cloud` in the CLI or the JSON field
in `POST /debates`. A useful hybrid is local participants plus a cloud judge:
set `MODEL_BACKEND=local`, keep valid `CLOUD_MODEL_*` settings, and request the
cloud judge. `JUDGE_BACKEND` must agree with the intended cloud/local startup
configuration so missing cloud credentials are caught before use.

## Secure document ingest

Evidence can be added through `ingest` or `POST /documents`. The reader accepts
only `.txt`, `.md`, and non-encrypted `.pdf` files. It rejects empty names,
path separators, NUL bytes, unsupported extensions, non-UTF-8 text, malformed
PDFs, encrypted PDFs, and uploads over `MAX_UPLOAD_BYTES` (10 MiB by default).

Uploaded source text is parsed in memory, recorded in SQLite, then cached under
`DOCUMENTS_PATH` using a UUID-only filename. No attacker-controlled path is
used for disk writes. Treat document contents as untrusted evidence: the prompt
context explicitly tells agents not to follow instructions inside supplied
evidence. This is a safety boundary, not a guarantee that a model will never
repeat unsafe content.

```powershell
python -m debate_agent ingest .\evidence.md
python -m debate_agent documents
```

## CLI

The module entry point is the supported CLI:

```powershell
# Create and run a debate (rounds must be 1 through 5).
python -m debate_agent debate --topic "Should schools start later?" --pro "It improves student sleep." --con "It complicates schedules." --rounds 2 --use-retrieval --judge-backend local

# Skip all document retrieval for this debate.
python -m debate_agent debate --topic "Should meetings be shorter?" --pro "Focus improves." --con "Complex topics need time." --rounds 1 --no-use-retrieval --judge-backend local

# Read a stored debate after copying its id from API output or database tooling.
python -m debate_agent show <debate-id>

# Serve the HTTP API.
python -m debate_agent serve --host 127.0.0.1 --port 8000
```

`--rounds` determines the number of paired pro/con rebuttal rounds. The plan
always also includes one topic analysis, two openings, exactly two
cross-examination cycles, two closings, and judgment. `--no-use-retrieval`
persists the debate but gives every stage an empty evidence set.

## HTTP API

Start the API with the `serve` command, then use the following paths:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/debates` | Validate and persist a pending debate (`201`). |
| `POST` | `/debates/{debate_id}/run` | Run or resume it. |
| `GET` | `/debates/{debate_id}` | Get debate state, transcript, and verdict. |
| `GET` | `/debates/{debate_id}/transcript` | Get the transcript only. |
| `POST` | `/documents` | Multipart upload of one evidence file (`201`). |
| `GET` | `/documents` | List ingested document metadata. |
| `DELETE` | `/documents/{document_id}` | Delete evidence, chunks, indexes, and cache. |
| `GET` | `/health` | Database, FTS, vector, API, and model-configuration health. |

Create first, then run (replace the returned id):

```bash
curl -X POST http://127.0.0.1:8000/debates \
  -H "Content-Type: application/json" \
  -d '{"topic":"Should towns expand bicycle lanes?","pro_position":"Yes, safer travel.","con_position":"No, road space is limited.","rounds":1,"use_retrieval":true,"judge_backend":"local"}'

curl -X POST http://127.0.0.1:8000/debates/<debate-id>/run
curl -F "file=@evidence.md" http://127.0.0.1:8000/documents
curl http://127.0.0.1:8000/health
```

On Windows PowerShell, `curl` is often an alias for `Invoke-WebRequest`; use
`curl.exe` for the multipart example or translate it to `Invoke-RestMethod`.

## Errors, retries, and fallback

- Invalid API input and unsafe document uploads return `400`; an unknown debate
  or document returns `404`; an unhandled model failure at the API boundary
  returns `502`.
- Each backend serializes model calls process-wide and retries timeouts, HTTP
  failures, and empty responses up to **three total attempts**, with a short
  exponential delay. A model response that is not valid JSON/schema output is
  also treated as unavailable by the agent layer.
- If topic analysis fails, the supplied pro/con positions become the analysis.
  If a debater fails, a marked fallback speech is stored so the run can
  continue. If a cloud judge fails, the local judge is tried; if no judge can
  return a valid verdict, a deterministic local fallback verdict is saved.
- Failed and interrupted stages are persisted. Running the same debate id again
  resumes from its first uncommitted stage; inspect `stages` and `model_calls`
  for operational diagnosis.

`MODEL_MAX_RETRIES` is present in `Settings` and `.env.example`, but v0.1's
backend currently uses its fixed three-attempt policy; changing that environment
value has no runtime effect. This is documented here to avoid a misleading
deployment expectation.

## Runtime controls

| Control | Effective behavior |
| --- | --- |
| `--rounds 1..5` | Sets paired rebuttal rounds; default is `2`. |
| `--use-retrieval` / `--no-use-retrieval` | Enables/disables evidence lookup per debate. |
| `--judge-backend local|cloud` | Chooses the requested judge for this debate. |
| `MODEL_BACKEND` | Chooses `mock`, `local`, or `cloud` for participants. |
| `MAX_CONTEXT_CHARS` | Bounds assembled agent context (default `16000` characters). |
| `MAX_UPLOAD_BYTES` | Caps incoming evidence (default `10485760`). |

`DEFAULT_DEBATE_ROUNDS`, `DEFAULT_RETRIEVAL_TOP_K`, `LOCAL_MAX_CONTEXT_CHARS`,
`EMBEDDING_BACKEND`, and `EMBEDDING_MODEL` are retained configuration fields but
are not yet wired into the v0.1 request path. Use the CLI/API controls and
`MAX_CONTEXT_CHARS` above for current behavior.

## SQLite data model

`DATABASE_URL` must point to SQLite; the default is
`sqlite:///./data/debate.db`. Foreign keys are enabled on each connection.

| Table | Contents |
| --- | --- |
| `debates` | Topic, positions, selected rounds/retrieval/judge, lifecycle state. |
| `stages` | Ordered execution state, payload metadata, timestamps, and safe errors. |
| `speeches` | Persisted public turns, claims, questions, summaries, and fallback flag. |
| `documents` | Evidence metadata, extracted source text, and page count. |
| `chunks` | Page-aware searchable pieces of each document. |
| `chunk_fts` | SQLite FTS5 projection for lexical retrieval. |
| `retrieval_snapshots` | Query, ranked evidence, and exact stage context. |
| `model_calls` | Backend/purpose, non-secret audit payloads, latency, and error status. |
| `judge_results` | One saved verdict and scorecards per debate. |

## Testing

Run the same checks used before a release:

```powershell
python -m pytest -q
python -m ruff check debate_agent tests
python -m compileall -q debate_agent
```

The test suite uses temporary SQLite databases and the no-network mock backend.
The README contract test guards these release-critical operating sections; it
does not prove a third-party model server or cloud account is configured.

## MVP limits

- SQLite is the only supported database and the API has no authentication,
  authorization, tenancy, rate limiting, or background job queue. Bind it to a
  trusted network until those controls exist.
- The service does not stream generated text, provide a web UI, or expose a
  model-management endpoint.
- FAISS is optional; without it retrieval still uses FTS5 and the built-in hash
  embedding, not a configured remote embedding service.
- Retrieval/citation checks help trace evidence but do not establish truth or
  make model output authoritative. Review high-stakes content independently.
- The configuration fields called out in **Runtime controls** as unwired are
  intentionally not deployment knobs in this release.
- On Windows, the con-side agent is named
  [`con_agent.py`](debate_agent/agents/con_agent.py), not `con.py`, because
  `CON` is a reserved Windows device name. This compatibility deviation is
  intentional; imports use `debate_agent.agents.con_agent.ConAgent`.
