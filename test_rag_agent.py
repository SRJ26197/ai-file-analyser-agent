
import os

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

# 1. Prepare sample documents
documents = [
    Document(
        page_content=(
            "Project Alpha had a data processing issue when handling "
            "more than 1000 records. The development team introduced "
            "batch processing to divide large datasets into smaller "
            "groups. This prevented processing failures."
        ),
        metadata={"source": "synthetic_document.txt", "page": 1}
    ),
    Document(
        page_content=(
            "Project Alpha completed three successful releases. "
            "The team also improved performance through code reviews "
            "and early identification of defects."
        ),
        metadata={"source": "synthetic_document.txt", "page": 2}
    )
]

# 2. Create embeddings and vector database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# 3. Create a document search tool
@tool
def search_documents(question: str) -> str:
    """Search the project documents for information relevant to a question."""

    results = vector_store.similarity_search(
        question,
        k=2
    )

    if not results:
        return "No relevant information found."

    return "\n\n".join(
        document.page_content for document in results
    )

# 4. Connect to Groq
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0
)

# 5. Create the agent
agent = create_agent(
    model=llm,
    tools=[search_documents],
    system_prompt=(
        "You are a document analysis agent. "
        "Use the search_documents tool whenever a question requires "
        "information from project documents. "
        "Answer using the retrieved information. "
        "If the documents do not contain the answer, say so."
    )
)

# 6. Ask the agent a question
question = "How did Project Alpha prevent data processing failures?"

result = agent.invoke({
    "messages": [
        {"role": "user", "content": question}
    ]
})

# 7. Display the execution
print("\n--- Agent Execution ---")

for message in result["messages"]:
    print("\nMessage type:", type(message).__name__)

    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)

    if message.content:
        print("Content:", message.content)

print("\n--- Final Answer ---")
print(result["messages"][-1].content)
