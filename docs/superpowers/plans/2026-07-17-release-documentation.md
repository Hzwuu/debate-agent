# Release Documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a truthful, runnable README and release-validation contract for the debate-agent MVP.

**Architecture:** The README is a contract over the public CLI, FastAPI API, environment-backed `Settings`, local retrieval pipeline, and SQLite persistence. A narrow pytest test asserts required operational sections exist before the document is created; existing behavioural tests and CLI/API smoke checks verify the cited commands.

**Tech Stack:** Python 3.11, pytest, Ruff, FastAPI, Typer, SQLite, Mermaid Markdown.

---

### Task 1: Define the README operational contract

**Files:**
- Create: `tests/test_readme_contract.py`
- Create: `README.md`

- [x] **Step 1: Write the failing test**

```python
def test_readme_documents_required_operational_contract() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in readme
```

- [x] **Step 2: Run the focused test to verify it fails**

Run: `python -m pytest -q tests/test_readme_contract.py`

Expected: FAIL because `README.md` is not present yet.

- [x] **Step 3: Write the minimal README**

Document only implemented capabilities: architecture and state Mermaid diagrams; mock/local/cloud configuration; secure ingest constraints; CLI/API/curl paths; persistence; known MVP limits and the Windows `con_agent.py` import deviation.

- [x] **Step 4: Run the focused test to verify it passes**

Run: `python -m pytest -q tests/test_readme_contract.py`

Expected: PASS.

### Task 2: Verify release-facing integration

**Files:**
- Modify if needed: `.env.example`
- Modify if needed: `pyproject.toml`

- [x] **Step 1: Compare documented environment variables to `Settings.model_fields`**

Run: `python -c "from debate_agent.config import Settings; print('\\n'.join(k.upper() for k in Settings.model_fields))"`

Expected: every documented environment variable is a real setting and no secret value is checked in.

- [x] **Step 2: Run the full release command set**

```powershell
python -m pytest -q
python -m ruff check debate_agent tests
python -m compileall -q debate_agent
```

Expected: each command exits 0.

- [x] **Step 3: Exercise documented commands in offline mock mode**

Run a complete CLI debate and an in-process ASGI `GET /health` request.

Expected: the CLI prints the final verdict and `/health` returns 200 with `api_available: true`.

- [x] **Step 4: Commit the scoped documentation and contract test**

```powershell
git add README.md .env.example pyproject.toml tests/test_readme_contract.py docs/superpowers/plans/2026-07-17-release-documentation.md
git commit -m "docs: add operational README"
```
