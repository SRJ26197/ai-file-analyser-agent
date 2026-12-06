
from document_processor import process_file
from vector_store import VectorStoreManager

# Process multiple file formats
files = [
    "sample.pdf",
    "sample.docx",
    "sample.xlsx"
]

all_documents = []

for file_path in files:
    documents = process_file(file_path)
    all_documents.extend(documents)

print("Total documents processed:", len(all_documents))

# Create the vector store manager
manager = VectorStoreManager()

# Create and populate ChromaDB
manager.create_vector_store(
    documents=all_documents
)

# Test document retrieval
question = "What did Project Alpha achieve?"

results = manager.search(question, k=3)

print("\nSearch results:")

for index, document in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Source:", document.metadata.get("source"))
    print("Content:", document.page_content)
