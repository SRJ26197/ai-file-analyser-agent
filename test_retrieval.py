
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load the same embedding model used during storage
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to the existing local ChromaDB database
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Ask a question
question = "What production issue did I prevent in DMS?"

# Search for the 3 most relevant chunks
results = vector_store.similarity_search(
    question,
    k=3
)

# Display the results
print("\nQuestion:", question)
print("\nRelevant information found:\n")

for index, document in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Page:", document.metadata.get("page"))
    print("Content:", document.page_content)
