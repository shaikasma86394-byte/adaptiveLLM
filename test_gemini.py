
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key not found!")
else:
    try:
        client = genai.Client(api_key=api_key)

        print("Connecting to Gemini...", flush=True)

        interaction = client.interactions.create(
            model="gemini-3.8-flash",
            input="Say hello in one sentence."
        )

        print("Response received!", flush=True)
        print(interaction.output_text)

    except Exception as e:
        print("ERROR:", repr(e), flush=True)
