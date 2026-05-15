"""
Exemplo prático: Context Window na API do Claude.
Demonstra como o modelo usa (e perde) contexto conforme a conversa avança,
e o custo em tokens de cada mensagem.
"""

import os
from dotenv import load_dotenv
import anthropic
import tiktoken

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHOPIC_API_KEY", ""))
enc = tiktoken.get_encoding("cl100k_base")

MODEL = "claude-haiku-4-5-20251001"
CONTEXT_LIMIT = 200_000  # Claude Haiku 4.5


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def messages_tokens(messages: list[dict]) -> int:
    return sum(count_tokens(m["content"]) for m in messages)


# ---------------------------------------------------------------------------
# 1. Mostrar o que cabe em diferentes janelas de contexto
# ---------------------------------------------------------------------------
def show_what_fits() -> None:
    print("=== O que cabe em cada janela de contexto? ===\n")

    word = "palavra "
    limits = [
        ("GPT-3       ", 4_096),
        ("GPT-4       ", 8_192),
        ("Claude 3    ", 200_000),
        ("Gemini 1.5  ", 1_000_000),
    ]

    # referências reais (tokens aproximados)
    references = [
        ("Tweet",              50),
        ("E-mail longo",      500),
        ("Artigo de blog",  1_500),
        ("Conto curto",     5_000),
        ("Romance (avg)",  90_000),
        ("Bíblia completa", 783_000),
    ]

    for model_name, limit in limits:
        fits = [name for name, tokens in references if tokens <= limit]
        print(f"  {model_name}  ({limit:>10,} tokens)  cabe: {', '.join(fits)}")
    print()


# ---------------------------------------------------------------------------
# 2. Conversa real: rastrear tokens consumidos por turno
# ---------------------------------------------------------------------------
def show_token_accumulation() -> None:
    print("=== Acumulação de tokens na conversa ===\n")
    print(f"  {'Turno':>5}  {'Tokens (turno)':>15}  {'Tokens (total)':>15}  {'% do limite':>12}  Mensagem")
    print(f"  {'-'*80}")

    messages = []
    system = "Você é um assistente técnico conciso."
    system_tokens = count_tokens(system)
    total = system_tokens

    exchanges = [
        ("O que é um LLM?", None),
        ("E o que é tokenização?", None),
        ("Dê um exemplo em Python.", None),
    ]

    for user_msg, _ in exchanges:
        messages.append({"role": "user", "content": user_msg})
        turn_tokens_before = count_tokens(user_msg)
        total += turn_tokens_before

        pct = total / CONTEXT_LIMIT * 100
        preview = user_msg[:40]
        print(f"  {'user':>5}  {turn_tokens_before:>15,}  {total:>15,}  {pct:>11.2f}%  {preview}")

        response = client.messages.create(
            model=MODEL,
            max_tokens=256,
            system=system,
            messages=messages,
        )
        reply = response.content[0].text
        messages.append({"role": "assistant", "content": reply})

        turn_tokens_after = response.usage.output_tokens
        total += turn_tokens_after
        pct = total / CONTEXT_LIMIT * 100
        preview = reply[:40].replace("\n", " ")
        print(f"  {'asst':>5}  {turn_tokens_after:>15,}  {total:>15,}  {pct:>11.2f}%  {preview}...")

    print()
    print(f"  Limite do modelo: {CONTEXT_LIMIT:,} tokens")
    print(f"  Usado até agora : {total:,} tokens ({total/CONTEXT_LIMIT*100:.2f}%)")
    print()


# ---------------------------------------------------------------------------
# 3. Demonstrar perda de contexto: o modelo "esquece" o que ficou fora
# ---------------------------------------------------------------------------
def show_context_loss() -> None:
    print("=== Perda de contexto: o modelo só enxerga o que está na janela ===\n")

    fato_secreto = "A cor favorita do usuário é azul-petróleo."

    # Conversa longa simulada que empurra o fato para fora (truncagem manual)
    mensagens_antigas = [
        {"role": "user",      "content": fato_secreto},
        {"role": "assistant", "content": "Anotado! Sua cor favorita é azul-petróleo."},
    ]

    # Simula contexto tão longo que truncamos as mensagens antigas
    contexto_truncado = [
        {"role": "user",      "content": "Qual é o resultado de 2 + 2?"},
        {"role": "assistant", "content": "4."},
        {"role": "user",      "content": "Qual é a minha cor favorita?"},
    ]

    print("  Cenário A — fato presente no contexto:")
    resp_com = client.messages.create(
        model=MODEL,
        max_tokens=64,
        messages=mensagens_antigas + [{"role": "user", "content": "Qual é a minha cor favorita?"}],
    )
    print(f"    Resposta: {resp_com.content[0].text.strip()}\n")

    print("  Cenário B — fato fora do contexto (truncado):")
    resp_sem = client.messages.create(
        model=MODEL,
        max_tokens=64,
        messages=contexto_truncado,
    )
    print(f"    Resposta: {resp_sem.content[0].text.strip()}\n")

    print("  → Sem o fato na janela, o modelo não tem como saber. Não alucina — admite.")
    print()


if __name__ == "__main__":
    show_what_fits()
    show_token_accumulation()
    show_context_loss()
