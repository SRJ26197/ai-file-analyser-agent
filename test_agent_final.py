
from agent import FileAnalyserAgent

# Initialize the agent
file_agent = FileAnalyserAgent()

# Ask a question
question = "What process did the team introduce for large datasets?"

print("\nQuestion:", question)

answer = file_agent.ask(question)

print("\nAgent Answer:")
print(answer)
