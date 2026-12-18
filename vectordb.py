import chromadb
from ollama import embed
from ollama import chat

documents = [
    "To reset your password, click 'Forgot password' on the login page.",
    "Our shop opens at 9 am and closes at 8 pm, Monday to Saturday.",
    "Refunds are available within 7 days of purchase with a receipt.",
    "We offer free delivery on orders above 500 rupees.",
    "Best biryani recipe: marinate chicken, layer with rice, cook on low heat.",
]

# Turn every document into an embedding
doc_vectors = embed(model="nomic-embed-text", input=documents).embeddings

# Store them in a vector db (mem)
client = chromadb.Client()
collection = client.get_or_create_collection(name="docs")
collection.add(
    ids=[str(i) for i in range(len(documents))],
    documents=documents,
    embeddings=doc_vectors,
)

# Search
while True:
    question = input("\nAsk: ")
    if question.lower() == "exit":
        break

    q_vector = embed(model="nomic-embed-text", input=question).embeddings[0]
    results = collection.query(query_embeddings=[q_vector], n_results=3)
    context = "\n".join(results["documents"][0])

    prompt = f"""Answer the question using ONLY the content below.
    If the answer is not in the context, say "I dont know."

    Context:
    {context}

    Questions: {question}"""

    stream = chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={"temperature": 0},
    )

    print("AI: ", end="")
    for chunk in stream:
        print(chunk.message.content, end="", flush=True)
    print()