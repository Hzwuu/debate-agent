"""Module entry point for Debate Agent."""


def main() -> None:
    """Run the command-line application when it is available."""
    try:
        from debate_agent.cli import app
    except ModuleNotFoundError as error:
        if error.name != "debate_agent.cli":
            raise
        raise SystemExit("The Debate Agent CLI is not installed yet.") from None

    app()


if __name__ == "__main__":
    main()
