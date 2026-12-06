
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from vector_store import VectorStoreManager


class RAGEngine:

    def __init__(self, vector_manager, api_key):

        # Reuse the existing vector store manager
        self.vector_manager = vector_manager

        if self.vector_manager.vector_store is None:
            raise ValueError(
                "Vector store has not been initialized."
            )

        # Initialize Groq LLM
        self.llm = ChatOpenAI(
            model="openai/gpt-oss-20b",
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            temperature=0
        )

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are an expert document analysis assistant. "
                "Answer questions using only the provided context. "
                "If the answer is not available in the context, "
                "clearly say that the documents do not contain "
                "the required information. "
                "Keep answers clear and concise."
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion:\n{question}"
            )
        ])

    def ask(self, question):

        retrieved_docs = self.vector_manager.search(
            question,
            k=4
        )

        if not retrieved_docs:
            return "No relevant information found."

        context = "\n\n".join(
            document.page_content
            for document in retrieved_docs
        )

        formatted_prompt = self.prompt.invoke({
            "context": context,
            "question": question
        })

        response = self.llm.invoke(formatted_prompt)

        return response.content
