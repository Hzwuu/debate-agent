# Higher Education AI Debate PDF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a Chinese, source-backed pro/con evidence packet PDF for debating comprehensive AI-assisted teaching adoption in higher education.

**Architecture:** Authoritative web sources are summarized in original language and translated into concise Chinese evidence cards. A ReportLab script generates the final PDF, then Poppler rendering and PDF text extraction validate visual and textual completeness.

**Tech Stack:** Python, ReportLab, pypdf, Poppler, official education-policy and research sources.

---

### Task 1: Research, generate, and verify the evidence packet

**Files:**
- Create: `D:\debate-agent pdf\高等教育AI辅助教学_正反方辩论资料包.pdf`
- Create: `D:\Documents\论文实验\debate-agent\tmp\pdfs\generate_higher_education_ai_packet.py`
- Create: `D:\Documents\论文实验\debate-agent\tmp\pdfs\rendered\higher_education_ai_packet-*.png`

- [ ] **Step 1: Collect source-backed evidence.**

Use official UNESCO, OECD, U.S. Department of Education, European Commission, and relevant peer-reviewed sources. Record title, publisher, date, URL, and the exact claim each source supports.

- [ ] **Step 2: Generate a styled PDF.**

Use ReportLab with a Unicode-capable Chinese font. Include cover, separate pro/con evidence sections, shared boundaries, and source list. Each evidence item must contain a claim, usable evidence, scope condition, and source identifier.

- [ ] **Step 3: Render and inspect the PDF.**

Run `pdftoppm -png` on the final PDF and inspect every page for clipping, font fallback, overlap, headers, footers, and page numbering.

- [ ] **Step 4: Validate text and final artifact.**

Use pypdf to verify the title, both side headings, common-boundary heading, and sources heading exist in extracted text. Confirm the final output path exists and report its page count.
