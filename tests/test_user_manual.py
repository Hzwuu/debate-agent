from pathlib import Path


def test_user_manual_contains_end_user_operations() -> None:
    manual = Path("docs/USER_MANUAL.md").read_text(encoding="utf-8")

    for heading in (
        "安装",
        "MockBackend",
        "导入资料",
        "Ollama",
        "CLI",
        "FastAPI",
        "常见问题",
        "当前限制",
    ):
        assert heading in manual

    assert "python -m debate_agent debate" in manual
    assert "POST" in manual
    assert "/debates" in manual
