
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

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

# 3. Make the tool available to the AI
tools = [count_words]
llm_with_tools = llm.bind_tools(tools)

# 4. Ask the AI a question
messages = [
    ("human", "Use the count_words tool to count the words in this sentence: "
              "'AI agents can use tools to perform tasks.'")
]

# 5. Get the AI's response
response = llm_with_tools.invoke(messages)

# 6. Execute the requested tool
for tool_call in response.tool_calls:
    selected_tool = {
        "count_words": count_words
    }[tool_call["name"]]

    tool_result = selected_tool.invoke(tool_call["args"])

    print("Tool executed:", tool_call["name"])
    print("Tool result:", tool_result)

    # 7. Send the result back to the AI
    messages.append(response)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": str(tool_result)
        }
    )

# 8. Ask the AI to provide the final answer
final_response = llm_with_tools.invoke(messages)

print("\nFinal AI answer:")
print(final_response.content)
