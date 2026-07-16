"""Role-specific model agents for debate turns and neutral analysis."""

from debate_agent.agents.base import BaseAgent
from debate_agent.agents.con_agent import ConAgent
from debate_agent.agents.judge import JudgeAgent
from debate_agent.agents.pro import ProAgent
from debate_agent.agents.topic_analyzer import TopicAnalyzerAgent

__all__ = [
    "BaseAgent",
    "ConAgent",
    "JudgeAgent",
    "ProAgent",
    "TopicAnalyzerAgent",
]
