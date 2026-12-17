from google import genai
from google.genai import types

client = genai.Client()

for temp in [0, 1.8]:
    print(f"\n--- temperature {temp} ---")
    for i in range(3):
        r = client.models.gemerate_content(
            model="gemini-3.1-flash-lite",
            contents="Suggest one name for a tea shop. Name only.",
            config=types.GenerateContentConfig(temperature=temp),
        )
        print(r.text)