"""Bootstrap package tests."""

import debate_agent


def test_package_exports_initial_version() -> None:
    """The package exposes its initial semantic version."""
    assert debate_agent.__version__ == "0.1.0"
