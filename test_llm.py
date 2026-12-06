
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Connect to Groq
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0
)

# 2. Create a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert document analyst. "
               "Explain concepts clearly and use simple language."),
    ("human", "Explain the following topic: {topic}")
])

# 3. Insert dynamic input into the prompt
formatted_prompt = prompt.invoke({
    "topic": "How does an AI agent work?"
})

# 4. Send the prompt to the model
response = llm.invoke(formatted_prompt)

# 5. Display the response
print(response.content)
