from ollama import chat

response = chat(
    model="llama3.2",
    messages=[
        {"role": "system", "content": "You are a patient teacher. Answer in 2 simple sentences."},
        {"role": "user", "content": "What is an embedding?"},
    ],
    options={"temperature": 0.7},
)

print(response.message.content)