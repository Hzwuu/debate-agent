# User Operation Manual Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide a Chinese, end-user-focused operating manual for installing, configuring, and running the debate system.

**Architecture:** The manual is a standalone Markdown document linked from the README. Its commands and routes are checked against the real CLI, FastAPI routes, Settings fields, and verified MockBackend workflow.

**Tech Stack:** Markdown, pytest, Typer CLI, FastAPI, Pydantic Settings.

---

### Task 1: Add user-manual documentation and navigation

**Files:**
- Create: `D:\Documents\论文实验\debate-agent\docs\USER_MANUAL.md`
- Modify: `D:\Documents\论文实验\debate-agent\README.md`
- Modify: `D:\Documents\论文实验\debate-agent\tests\test_documentation.py`

- [ ] **Step 1: Write a failing documentation-contract test.**

```python
def test_user_manual_contains_operational_sections() -> None:
    manual = Path("docs/USER_MANUAL.md").read_text(encoding="utf-8")
    for heading in ["安装", "MockBackend", "导入资料", "Ollama", "CLI", "FastAPI", "常见问题", "当前限制"]:
        assert heading in manual
    assert "python -m debate_agent debate" in manual
    assert "POST /debates" in manual
```

- [ ] **Step 2: Run the focused test and confirm it fails because the manual is absent.**

Run: `python -m pytest tests/test_documentation.py::test_user_manual_contains_operational_sections -v`  
Expected: FAIL with `FileNotFoundError` for `docs/USER_MANUAL.md`.

- [ ] **Step 3: Write the manual and README link.**

`docs/USER_MANUAL.md` must contain the validated installation sequence, MockBackend first-run command, supported TXT/Markdown/PDF ingestion, RAG on/off, real-model `.env` examples, all public CLI commands, server launch, curl routes, expected result explanation, common errors/security reminders, 8GB recommendations, current limitations, and the Windows `con_agent.py` naming note. Add a README link titled `用户操作手册`.

- [ ] **Step 4: Run documentation and full verification.**

Run: `python -m pytest tests/test_documentation.py -v; python -m pytest -q; python -m ruff check debate_agent tests`  
Expected: documentation contract and full suite pass; Ruff reports no violations.

- [ ] **Step 5: Commit the user manual.**

Run: `git add docs/USER_MANUAL.md README.md tests/test_documentation.py docs/superpowers/plans/2026-07-17-user-manual.md; git commit -m "docs: add end-user operation manual"`
