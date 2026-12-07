import requests

url = "http://localhost:11434/api/chat"

data = {
    "model": "llama3.2:3b",
    "messages": [
        {
            "role": "user",
            "content": "Explain tomato early blight in simple words."
        }
    ],
    "stream": False
}

response = requests.post(url, json=data, timeout=120)

print(response.json()["message"]["content"])