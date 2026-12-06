
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Sample text
text = "Prevented a production issue by implementing batching."

# 3. Convert text into an embedding
vector = embeddings.embed_query(text)

# 4. Display the result
print("Original text:", text)
print("\nEmbedding dimensions:", len(vector))
print("\nFirst 10 embedding values:", vector[:10])
