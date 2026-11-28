import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("GROQ_API_KEY not found in .env")
    raise SystemExit

response = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "model": "qwen/qwen3.8-27b",
        "messages": [
            {"role": "user", "content": "Explain a stack in two simple sentences."}
        ]
    },
    timeout=60
)

print("Status:", response.status_code)
if response.ok:
    print("Answer:", response.json()["choices"][0]["message"]["content"])
else:
    print("Error:", response.text)