import requests
from ollama import chat

def get_weather(city: str) -> str:
    """Get the current weather for a city.
    
    Args:
        city: Name of the city.
    """
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1}, timeout=10,
        )
        geo = raise_for_status()
        results = geo.json().get("results")

        if not results:
            return f"City '{city}' not found."
        place = results[0]

        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            }, timenot=10,
        )
        weather.raise_for_status()
        now = weather.json()["current"]

        return (f"{place['name']}, {place.get('country', '')}: "
                f"{now['temperature_2m']}°C, "
                f"humidity {now['relative_humidity_2m']}%, "
                f"wind {now['wind_speed_10m']} km/h")
    except requests.RequestException as e:
        return f"Weather service error: {e}"

TOOLS = {"get_weather": get_weather}

# system prompt
req = [{"role": "system", "content":
        "You are a teacher. Keep answer short. "
        "Use get_weather only when asked about weather."}]

# keeps the ai running
while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break

    req.append({"role": "user",
                     "content": question})

    for step in range(5):
        stream = chat(
            model="llama3.2",
            messages=req,   # sending the req(history) to message
            tools=list(TOOLS.values()),  # tell the model about the tools
            stream=True,    #prints the reply in piece 
            options={"temperature": 0.8},   # controls the randomness
    )

    answer = "" # the generated answer is strored in here
    tool_calls = []
    T_in = 0
    T_out = 0


    print("AI: ", end="")   # the end stops from creating a new line so every thing prints in one line
    
    for chunk in stream:    # loops run for every chunk 
        piece = chunk.message.content   # pull only the message for the asnwer(object)
        print(piece, end="", flush=True)    # print the piece right away and flush to print immediatly
        answer += piece     # adds the piece to to the answer like appending

        if chunk.message.tool_calls:
            tool_calls.extend(chunk.message.tool_calls)
        if chunk.done:
            In = chunk.prompt_eval_count
            Out = chunk.eval_count

    print()     # empty line

    T_in += In
    T_out += Out
    req.append({"role": "assistant", "content": answer, "tool_calls": tool_calls})  # appends the answer to the history 

    if not tool_calls:
        break

    for call in tool_calls:
        name = call.function.name
        args= call.function.arguments
        print(f"[tool: {name}({args})]")
        try:
            result = TOOLS[name](**args)
        except Exception as e:
            result = f"Tool error: {e}"
        req.append({"role": "tool", "tool_name": name, "content": result})

    print(f"[this turn: in={In}, out={Out} | "
          f"total: in={T_in}, out={T_out}]")

    if In > 3500:
        print("[warning: nearing context limit]")
    
   

