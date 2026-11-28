
import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    print("OPENROUTER_API_KEY not found")
    raise SystemExit

response = requests.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    },
    json={
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "messages": [
            {
                "role": "user",
                "content": "Explain binary search and its time complexity."
            }
        ]
    },
    timeout=120
)

print("Status:", response.status_code)

if response.ok:
    print("Answer:", response.json()["choices"][0]["message"]["content"])
else:
    print("Error:", response.text)
