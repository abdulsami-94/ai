from ollama import chat

# system prompt
req = [{ "role": "system", "content": "You are a teacher. Keep answers short" }]

T_in = 0
T_out = 0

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

        if chunk.done:
            In = chunk.prompt_eval_count
            Out = chunk.eval_count

    print()     # empty line

    T_in += In
    T_out += Out

    print(f"[this turn: in={In}, out={Out} | "
          f"total: in={T_in}, out={T_out}]")

    if In > 3500:
        print("[warning: nearing context limit]")
    
    req.append({"role": "assistant", "content": answer})  # appends the answer to the history 

