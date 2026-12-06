
from langchain.agents import create_agent
from langchain_core.tools import tool

from rag_engine import RAGEngine


class FileAnalyserAgent:

    def __init__(self):

        # Initialize the RAG engine
        self.rag_engine = RAGEngine()

        # Create document search tool
        @tool
        def search_documents(question: str) -> str:
            """Search uploaded documents and answer questions using their content."""

            return self.rag_engine.ask(question)

        self.tools = [search_documents]

        # Create the LangGraph agent
        self.agent = create_agent(
            model=self.rag_engine.llm,
            tools=self.tools,
            system_prompt=(
                "You are an intelligent file analysis assistant. "
                "Use the search_documents tool whenever a question "
                "requires information from uploaded documents. "
                "Never invent information. "
                "If the documents do not contain the answer, "
                "clearly communicate that."
            )
        )

    def ask(self, question):

        result = self.agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        })

        return result["messages"][-1].content
