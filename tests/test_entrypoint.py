"""Tests for the deferred command-line entry point."""

import builtins

import pytest

from debate_agent import __main__ as entrypoint


def test_main_defers_missing_cli_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing future CLI exits with an intentional, concise message."""
    original_import = builtins.__import__

    def intercept_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "debate_agent.cli":
            raise ModuleNotFoundError(
                "No module named 'debate_agent.cli'",
                name="debate_agent.cli",
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", intercept_import)

    with pytest.raises(SystemExit) as exit_info:
        entrypoint.main()

    assert str(exit_info.value) == "The Debate Agent CLI is not installed yet."
    assert "ModuleNotFoundError" not in str(exit_info.value)
    assert "Traceback" not in str(exit_info.value)


def test_main_reraises_missing_dependencies_from_cli_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a missing CLI module itself is deferred."""
    original_import = builtins.__import__

    def intercept_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "debate_agent.cli":
            raise ModuleNotFoundError(
                "No module named 'cli_dependency'",
                name="cli_dependency",
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", intercept_import)

    with pytest.raises(ModuleNotFoundError) as error_info:
        entrypoint.main()

    assert error_info.value.name == "cli_dependency"
