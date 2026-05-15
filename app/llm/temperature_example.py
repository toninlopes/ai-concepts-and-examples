"""
Exemplo prático: efeito da temperatura na geração do Claude.
Mostra como o mesmo prompt produz respostas diferentes conforme
temperature varia de 0 (determinístico) a 1 (criativo).
"""

import os
from dotenv import load_dotenv
import anthropic
import numpy as np

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHOPIC_API_KEY", ""))
MODEL = "claude-haiku-4-5-20251001"


def ask(prompt: str, temperature: float, max_tokens: int = 120) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


# ---------------------------------------------------------------------------
# 1. O que temperatura faz matematicamente (softmax com escala)
# ---------------------------------------------------------------------------
def show_math() -> None:
    print("=== O que temperatura faz nos logits ===\n")

    # logits hipotéticos para os próximos 5 tokens candidatos
    tokens = ["gato", "cachorro", "pássaro", "peixe", "cobra"]
    logits = np.array([3.0, 2.5, 1.8, 1.2, 0.5])

    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    print(f"  {'Token':>10}  {'Logit':>7}", end="")
    for t in [0.1, 0.5, 1.0, 1.5]:
        print(f"  {'T='+str(t):>8}", end="")
    print()
    print(f"  {'-'*65}")

    rows = []
    for i, (tok, logit) in enumerate(zip(tokens, logits)):
        probs = {t: softmax(logits / t)[i] for t in [0.1, 0.5, 1.0, 1.5]}
        rows.append((tok, logit, probs))

    for tok, logit, probs in rows:
        print(f"  {tok:>10}  {logit:>7.1f}", end="")
        for t in [0.1, 0.5, 1.0, 1.5]:
            print(f"  {probs[t]:>7.1%}", end="")
        print()

    print()
    print("  T→0 : concentra toda a probabilidade no token mais provável (determinístico)")
    print("  T→∞ : distribui igualmente entre todos os tokens (aleatório puro)")
    print()


# ---------------------------------------------------------------------------
# 2. Mesmo prompt, temperaturas diferentes — respostas reais da API
# ---------------------------------------------------------------------------
def show_creative_vs_deterministic() -> None:
    prompt = "Complete em uma frase: 'A inteligência artificial é...'"

    print("=== Criatividade vs. determinismo (mesmo prompt, 3 temperaturas) ===\n")
    print(f"  Prompt: {prompt!r}\n")

    for temp in [0.0, 0.5, 1.0]:
        # Chama duas vezes para mostrar variabilidade (ou falta dela)
        r1 = ask(prompt, temp, max_tokens=60)
        r2 = ask(prompt, temp, max_tokens=60)
        same = "idêntica" if r1 == r2 else "diferente"
        print(f"  temperature={temp}  (2ª chamada é {same})")
        print(f"    1ª: {r1}")
        print(f"    2ª: {r2}")
        print()


# ---------------------------------------------------------------------------
# 3. Casos de uso ideais para cada faixa
# ---------------------------------------------------------------------------
def show_use_cases() -> None:
    print("=== Temperatura certa para cada tarefa ===\n")

    cases = [
        (0.0,  "Extração de dados",      "Liste o CPF e nome do documento: 'João Silva, CPF 123.456.789-00'"),
        (0.2,  "Código / SQL",            "Escreva uma função Python que retorna o fatorial de n."),
        (0.7,  "Redação profissional",    "Escreva um parágrafo de abertura para um e-mail de vendas de software B2B."),
        (1.0,  "Brainstorm / criatividade","Dê 3 nomes criativos para um app de meditação focado em desenvolvedores."),
    ]

    for temp, label, prompt in cases:
        print(f"  [{label}]  temperature={temp}")
        response = ask(prompt, temp, max_tokens=100)
        print(f"  Prompt  : {prompt}")
        print(f"  Resposta: {response}")
        print()


if __name__ == "__main__":
    show_math()
    show_creative_vs_deterministic()
    show_use_cases()
