import os
import anthropic
from dotenv import load_dotenv

load_dotenv()

ANTHOPIC_API_KEY = os.getenv("ANTHOPIC_API_KEY", "")
client = anthropic.Anthropic(api_key=ANTHOPIC_API_KEY)


if __name__ == "__main__":
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        system="Você é um assistente direto e técnico.",
        temperature=0.9,
        messages=[
            {
                "role": "user",
                "content": "Explique RAG em duas linhas.",
            },
        ],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["title", "description"],
                    "additionalProperties": False,
                },
            }
        },
    )
    print(response.content[0].text)
    print(
        f"Tokens usados: {response.usage.input_tokens} in / {response.usage.output_tokens} out"
    )
