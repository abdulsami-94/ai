from ollama import embed

sentences = [
    "How do I reset my password?",
    "Best biryani recipe",
    "Our shop opens at 9 am",
]

question = "Tell me a food recipe?"

result = embed(model="nomic-embed-text", input=sentences + [question])
vectors = result.embeddings
q = vectors[-1]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = sum(x * x for x in a) ** 0.5
    size_b = sum(y * y for y in b) ** 0.5
    return dot / (size_a * size_b)

print("Numbers per embedding:", len(q))

for sentence, vectors in zip(sentences, vectors):
    print(round(cosine(q, vectors), 3), sentence)