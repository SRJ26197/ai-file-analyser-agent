
import os

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

# 1. Create a synthetic document (safe test data)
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

# 2. Convert document text into embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Store the embeddings in an in-memory vector database
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# 4. Ask a question
question = "How did the team prevent data processing failures?"

# 5. Retrieve relevant document chunks
retrieved_docs = vector_store.similarity_search(
    question,
    k=2
)

context = "\n\n".join(
    document.page_content for document in retrieved_docs
)

print("\nRetrieved information:")
print(context)

# 6. Connect to Groq
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0
)

# 7. Create the RAG prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a document analysis assistant. "
        "Answer using only the provided context. "
        "If the answer is not available in the context, say so."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion:\n{question}"
    )
])

# 8. Send retrieved context and question to the LLM
formatted_prompt = prompt.invoke({
    "context": context,
    "question": question
})

response = llm.invoke(formatted_prompt)

# 9. Display the final answer
print("\nFinal RAG Answer:")
print(response.content)
