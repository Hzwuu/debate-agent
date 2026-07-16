"""Module entry point for Debate Agent."""


def main() -> None:
    """Run the command-line application when it is available."""
    from debate_agent.cli import app

    app()


if __name__ == "__main__":
    main()
