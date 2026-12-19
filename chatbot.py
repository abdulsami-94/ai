from ollama import chat

# system prompting
messages = [
    {
        "role": "system", 
        "content": "You are a patient teacher. Keep answers short."
    }
]

while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break

    messages.append({"role": "user", 
                     "content": question})

    stream = chat(
        model="llama3.2",
        messages=messages,
        stream=True, # prints the replay piece by piece, , not waiting for all at once to prinr 
        options={"temperature": 0.1}, # temperature - controlling randomness
    )

    answer = ""
    print("AI: ", end="")
    for chunk in stream:
        piece = chunk.message.content
        print(piece, end="", flush=True)
        answer += piece
    print()

    messages.append({"role": "assistant", 
                     "content": answer})