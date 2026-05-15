import os
from ollama import Client
from app.rag.core.chroma_db import ChromaDB


class LLMConnection:
    def __init__(self, model_name: str, role: str):
        self.model_name = model_name
        self.role = role
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.client = Client(host=host)
        self.chroma_db = ChromaDB()

    def ask(self, prompt: str, max_tokens: int = 128) -> str:

        chunks = self.chroma_db.query_chunks(prompt, n_results=5)
        context = "\n".join(chunks["documents"][0]) if chunks["documents"] else ""
        full_prompt = f"{context}\n\n{prompt}" if context else prompt

        full_prompt = f"""
        Você é um assistente. Use apenas o contexto abaixo para responder.

        CONTEXTO:
        {context}

        PERGUNTA DO USUÁRIO:
        {prompt}
        """

        print("FULL PROMPT")
        print(full_prompt)

        response = self.client.chat(
            model=self.model_name,
            messages=[{"role": self.role, "content": full_prompt}],
        )

        return response


if __name__ == "__main__":
    llm = LLMConnection(model_name="llama3.2", role="assistant")
    response = llm.ask("Qual a taxa de inscrição?")
    print(response)
