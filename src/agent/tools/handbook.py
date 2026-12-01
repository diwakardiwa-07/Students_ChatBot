"""RAG tool: search the handbook vector store."""
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool


def make_handbook_tool(retriever: BaseRetriever) -> BaseTool:
    """Build the search tool around a retriever (injected so it can be faked in tests)."""

    @tool
    def search_handbook(query: str) -> str:
        """Search the ABC College student handbook. Use this for any question about
        attendance, fees, library, exams, hostel, scholarships or college contacts."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant information found in the handbook."
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    return search_handbook