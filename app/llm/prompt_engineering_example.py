"""
Exemplo prático: técnicas de Prompt Engineering.
Demonstra zero-shot, few-shot, chain-of-thought, system prompt e
role prompting usando a API do Claude — mostrando o impacto de cada
técnica na qualidade e formato da resposta.
"""

import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHOPIC_API_KEY", ""))
MODEL = "claude-haiku-4-5-20251001"

SEPARATOR = "─" * 64


def ask(user: str, system: str = "", max_tokens: int = 300) -> str:
    kwargs = dict(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": user}],
    )
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text.strip()


# ---------------------------------------------------------------------------
# 1. Zero-shot vs. Few-shot
# ---------------------------------------------------------------------------
def show_zero_vs_few_shot() -> None:
    print("=== 1. Zero-shot vs. Few-shot ===\n")

    tarefa = "Classifique o tom do texto: 'O prazo foi ontem e o cliente está furioso.'"

    r_zero = ask(tarefa, max_tokens=60)
    print(f"  [Zero-shot]\n  Prompt: {tarefa!r}\n  Resposta: {r_zero}\n")

    few_shot_prompt = """Classifique o tom em UMA palavra (Urgente/Neutro/Positivo).

Texto: "Tudo certo, entrega confirmada para amanhã."
Tom: Positivo

Texto: "Precisamos da correção até as 18h ou perdemos o contrato."
Tom: Urgente

Texto: "A reunião foi remarcada para quinta."
Tom: Neutro

Texto: "O prazo foi ontem e o cliente está furioso."
Tom:"""

    r_few = ask(few_shot_prompt, max_tokens=10)
    print(f"  [Few-shot — 3 exemplos forçam formato de 1 palavra]\n  Resposta: {r_few}\n")
    print(SEPARATOR + "\n")


# ---------------------------------------------------------------------------
# 2. Chain-of-Thought (CoT)
# ---------------------------------------------------------------------------
def show_chain_of_thought() -> None:
    print("=== 2. Chain-of-Thought (CoT) ===\n")

    problema = (
        "Uma loja tem 3 prateleiras. Cada prateleira tem 4 caixas. "
        "Cada caixa tem 6 itens. 10% dos itens estão danificados. "
        "Quantos itens estão em boas condições?"
    )

    r_direto = ask(problema, max_tokens=60)
    print(f"  [Sem CoT — resposta direta]\n  {r_direto}\n")

    cot_prompt = problema + "\n\nPense passo a passo antes de dar a resposta final."
    r_cot = ask(cot_prompt, max_tokens=200)
    print(f"  [Com CoT — 'pense passo a passo']\n  {r_cot}\n")
    print(SEPARATOR + "\n")


# ---------------------------------------------------------------------------
# 3. System prompt: persona e restrições
# ---------------------------------------------------------------------------
def show_system_prompt() -> None:
    print("=== 3. System prompt: persona e restrições ===\n")

    pergunta = "Como eu faço para melhorar meu código Python?"

    r_sem = ask(pergunta, max_tokens=120)
    print(f"  [Sem system prompt]\n  {r_sem}\n")

    system_persona = (
        "Você é um engenheiro sênior de Python com 15 anos de experiência. "
        "Responda sempre em bullet points concisos, máximo 4 pontos. "
        "Nunca use introduções como 'Claro!' ou 'Ótima pergunta!'. "
        "Vá direto ao ponto."
    )
    r_com = ask(pergunta, system=system_persona, max_tokens=150)
    print(f"  [Com system prompt — persona + restrições de formato]\n  {r_com}\n")
    print(SEPARATOR + "\n")


# ---------------------------------------------------------------------------
# 4. Role prompting
# ---------------------------------------------------------------------------
def show_role_prompting() -> None:
    print("=== 4. Role prompting ===\n")

    topico = "Explique o que é uma API REST."

    roles = [
        ("Professor para iniciantes",
         "Você é um professor explicando tecnologia para alunos do ensino médio sem conhecimento de programação. Use analogias do dia a dia."),
        ("Tech lead em code review",
         "Você é um tech lead respondendo perguntas técnicas de forma direta e densa. Assuma que o interlocutor é um dev pleno."),
    ]

    for role_label, system in roles:
        r = ask(topico, system=system, max_tokens=150)
        print(f"  [Role: {role_label}]\n  {r}\n")

    print(SEPARATOR + "\n")


# ---------------------------------------------------------------------------
# 5. Prompt negativo: dizer o que NÃO fazer
# ---------------------------------------------------------------------------
def show_negative_prompting() -> None:
    print("=== 5. Instrução negativa vs. positiva ===\n")

    pergunta = "Me dê um resumo de machine learning."

    r_sem = ask(pergunta, max_tokens=120)
    print(f"  [Sem restrição]\n  {r_sem[:300]}...\n")

    system_neg = (
        "Responda em no máximo 3 frases. "
        "Não use listas. Não use markdown. Não repita o termo 'machine learning' mais de uma vez."
    )
    r_neg = ask(pergunta, system=system_neg, max_tokens=120)
    print(f"  [Com restrições negativas]\n  {r_neg}\n")

    print(SEPARATOR + "\n")


# ---------------------------------------------------------------------------
# 6. Structured output: forçar JSON via prompt
# ---------------------------------------------------------------------------
def show_structured_output() -> None:
    print("=== 6. Structured output: forçar JSON via prompt ===\n")

    prompt_json = """Analise o seguinte texto e retorne APENAS um JSON válido, sem markdown, sem explicação.
Campos obrigatórios: "sentimento" (positivo/negativo/neutro), "urgencia" (alta/media/baixa), "resumo" (string, max 10 palavras).

Texto: "O servidor caiu em produção! Clientes não conseguem acessar o sistema há 2 horas. Precisamos de uma solução agora!"
"""

    r = ask(prompt_json, max_tokens=100)
    print(f"  Resposta:\n  {r}\n")
    print(SEPARATOR + "\n")


if __name__ == "__main__":
    show_zero_vs_few_shot()
    show_chain_of_thought()
    show_system_prompt()
    show_role_prompting()
    show_negative_prompting()
    show_structured_output()
