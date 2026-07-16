"""Regression contract for the README's release-critical guidance."""

from pathlib import Path


def test_readme_documents_required_operational_contract() -> None:
    """Operators can find every supported setup and safety boundary in one place."""
    readme = Path("README.md").read_text(encoding="utf-8")

    required_fragments = (
        "## Features",
        "## Architecture",
        "```mermaid",
        "## Deployment on an 8 GB machine",
        "## Model configuration",
        "Ollama",
        "LM Studio",
        "llama.cpp",
        "Alibaba Cloud",
        "## Secure document ingest",
        "## CLI",
        "## HTTP API",
        "curl",
        "## Testing",
        "## Errors, retries, and fallback",
        "## Runtime controls",
        "--no-use-retrieval",
        "## SQLite data model",
        "## MVP limits",
        "con_agent.py",
    )

    for fragment in required_fragments:
        assert fragment in readme
