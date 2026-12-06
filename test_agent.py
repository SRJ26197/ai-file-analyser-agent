
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

# 1. Define the tool
@tool
def count_words(text: str) -> int:
    """Count the number of words in the given text."""
    return len(text.split())

# 2. Connect to Groq
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0
)

# 3. Create the AI agent
agent = create_agent(
    model=llm,
    tools=[count_words],
    system_prompt="You are a helpful assistant. Use the count_words tool when asked to count words."
)

# 4. Give the agent a task
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Count the words in this sentence: AI agents can use tools to perform tasks."
        }
    ]
})

# 5. Display the agent's execution
print("\n--- Agent Execution ---")

for message in result["messages"]:
    print("\nMessage type:", type(message).__name__)

    if message.content:
        print("Content:", message.content)

    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)

print("\n--- Final Answer ---")
print(result["messages"][-1].content)
