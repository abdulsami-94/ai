from ollama import chat

# system prompt
messages = [
    {
        "role": "system",
        "content": "You are a teacher. Keep answers short"
    }
]

# keeps the ai running
while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break

    messages.append({"role": "user",
                     "content": question})

    stream = chat(
        model="llama3.2",
        messages=messages,
        stream=True,    #prints the reply in piece 
        options={"temperature": 0.8},   # controls the randomness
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