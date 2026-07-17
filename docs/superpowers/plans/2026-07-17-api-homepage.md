# API Homepage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Return a polished Chinese HTML homepage with status 200 at `GET /` without changing the existing API surface.

**Architecture:** Register one `HTMLResponse` route inside the existing `create_app()` factory. The page is self-contained HTML/CSS with static links to `/docs` and `/health`; the API test verifies content and leaves all existing routes covered by regression tests.

**Tech Stack:** FastAPI, HTMLResponse, pytest, httpx ASGI transport.

---

### Task 1: Add and verify the homepage route

**Files:**
- Modify: `D:\Documents\论文实验\debate-agent\debate_agent\api.py`
- Modify: `D:\Documents\论文实验\debate-agent\tests\test_api.py`

- [ ] **Step 1: Write the failing root-route contract.**

```python
response = await client.get("/")
assert response.status_code == 200
assert "text/html" in response.headers["content-type"]
assert "Debate Agent" in response.text
assert "多智能体辩论系统 API 服务已正常运行" in response.text
assert 'href="/docs"' in response.text
assert 'href="/health"' in response.text
```

- [ ] **Step 2: Run the focused test and confirm the existing root route returns 404.**

Run: `python -m pytest tests/test_api.py::test_api_homepage_returns_chinese_html -v`  
Expected: FAIL because status code is `404`.

- [ ] **Step 3: Add the minimal self-contained `HTMLResponse` route.**

Import `HTMLResponse` and register `@app.get("/", response_class=HTMLResponse, include_in_schema=False)` inside `create_app()`. Return centered inline-CSS HTML with status badge, two links and all requested endpoint strings.

- [ ] **Step 4: Verify focused and full API behavior.**

Run: `python -m pytest tests/test_api.py -v; python -m pytest -q; python -m ruff check debate_agent tests`  
Expected: homepage test and all existing API tests pass; Ruff reports no violations.
