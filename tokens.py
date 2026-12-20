from ollama import chat

response = chat(
    model="llama3.2",
    messages=[
        {"role": "system", "content": "You are teaching AI and machine learning. Answer in 2 sentences."},
        {"role": "user", "content": "What is an embedding?"},
],
)

print(response.message.content)
print("\nTokens in the prompts:", response.prompt_eval_count)
print("Tokens in the answer:", response.eval_count)

