
from rag_engine import RAGEngine

# Initialize the RAG engine
rag_engine = RAGEngine()

# Ask a question
question = "What was Project Alpha's annual revenue?"

print("\nQuestion:", question)

# Generate the answer
answer = rag_engine.ask(question)

print("\nAnswer:")
print(answer)
