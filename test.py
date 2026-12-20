from ollama import chat

# system prompt
req = [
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

    req.append({"role": "user",
                     "content": question})

    stream = chat(
        model="llama3.2",
        messages=req,   # sending the req(history) to message
        stream=True,    #prints the reply in piece 
        options={"temperature": 0.8},   # controls the randomness
    )

    answer = "" # the generated answer is strored in here
    print("AI: ", end="")   # the end stops from creating a new line so every thing prints in one line
    
    for chunk in stream:    # loops run for every chunk 
        piece = chunk.message.content   # pull only the message for the asnwer(object)
        print(piece, end="", flush=True)    # print the piece right away and flush to print immediatly
        answer += piece     # adds the piece to to the answer like appending
    print()     # empty line

    req.append(     # appends the answer to the history
        {
            "role": "assistant",
            "content": answer
        }
    ) 

print("\nIn:", req.prompt_eval_count)
print("\nOut:", req.eval_count)