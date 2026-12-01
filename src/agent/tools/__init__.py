from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool

from src.agent.tools.calculator import calculator
from src.agent.tools.handbook import make_handbook_tool


def get_tools(retriever: BaseRetriever) -> list[BaseTool]:
    """All tools available to the agent."""
    return [make_handbook_tool(retriever), calculator]


__all__ = ["calculator", "get_tools", "make_handbook_tool"]