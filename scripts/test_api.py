import requests
from fashion_trend_intel.config import cfg

# script pour vérifier que le token et .env soient bien configurés


API_URL = "https://router.huggingface.co/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {cfg.HF_TOKEN}",
}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

response = query({
    "messages": [
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ],
    "model": "HuggingFaceTB/SmolLM3-3B:hf-inference"
})

print(response["choices"][0]["message"])
