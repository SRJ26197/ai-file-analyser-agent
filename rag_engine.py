
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from vector_store import VectorStoreManager


class RAGEngine:

    def __init__(self):

        # Initialize vector store manager
        self.vector_manager = VectorStoreManager()

        # Load existing vector database
        self.vector_manager.load_vector_store()

        # Initialize Groq LLM
        self.llm = ChatOpenAI(
            model="openai/gpt-oss-20b",
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ["GROQ_API_KEY"],
            temperature=0
        )

        # Create the RAG prompt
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

        # Step 1: Retrieve relevant information
        retrieved_docs = self.vector_manager.search(
            question,
            k=4
        )

        if not retrieved_docs:
            return "No relevant information found."

        # Step 2: Combine retrieved content
        context = "\n\n".join(
            document.page_content
            for document in retrieved_docs
        )

        # Step 3: Create prompt
        formatted_prompt = self.prompt.invoke({
            "context": context,
            "question": question
        })

        # Step 4: Generate answer
        response = self.llm.invoke(formatted_prompt)

        return response.content
