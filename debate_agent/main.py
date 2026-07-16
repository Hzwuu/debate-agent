"""ASGI export used by Uvicorn and deployment tooling."""

from debate_agent.api import create_app


app = create_app()
