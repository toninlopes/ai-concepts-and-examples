"""
Exemplo prático: diferença entre modelo base (pré-treino) e modelo fine-tuned.
Usa a API do Claude para simular o comportamento de cada estágio:
  - Modo "base": completion pura, sem instrução — o modelo completa o texto
  - Modo "instruct": modelo alinhado via fine-tuning + RLHF responde perguntas
Também demonstra fine-tuning via few-shot no prompt (in-context learning),
que é a forma acessível sem retreinar os pesos.
"""

import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHOPIC_API_KEY", ""))
MODEL = "claude-haiku-4-5-20251001"


def ask(system: str, user: str, max_tokens: int = 200) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text.strip()


# ---------------------------------------------------------------------------
# 1. Modelo "base" vs. modelo "instruct"
#    Base: apenas completa o texto (não segue instrução)
#    Instruct: treinado para seguir instruções (fine-tuning + RLHF)
# ---------------------------------------------------------------------------
def show_base_vs_instruct() -> None:
    print("=== Base vs. Instruct ===\n")

    prompt = "A diferença entre RNA e DNA é"

    # Simula comportamento base: sem system prompt, pede completion pura
    system_base = (
        "Você é um modelo de linguagem base. Apenas complete o texto fornecido "
        "de forma natural e contínua, sem formatação, sem saudação, sem explicação. "
        "Continue a frase diretamente."
    )
    # Simula comportamento instruct: modelo alinhado, formatado, útil
    system_instruct = "Você é um assistente técnico e preciso."

    print(f"  Prompt: '{prompt}'\n")

    r_base = ask(system_base, prompt, max_tokens=120)
    print(f"  [MODELO BASE — completion pura]\n  {r_base}\n")

    r_instruct = ask(system_instruct, f"Explique: {prompt}", max_tokens=150)
    print(f"  [MODELO INSTRUCT — resposta estruturada]\n  {r_instruct}\n")


# ---------------------------------------------------------------------------
# 2. Fine-tuning via few-shot (in-context learning)
#    Mostra como exemplos no prompt "ensinam" o formato sem retreinar os pesos
# ---------------------------------------------------------------------------
def show_few_shot_finetuning() -> None:
    print("=== Fine-tuning sem retreinar: few-shot no prompt ===\n")

    # Tarefa: classificar sentimento de reviews de software com formato fixo
    system = "Você é um classificador de sentimento."

    # Zero-shot: sem exemplos
    zero_shot = "Classifique o sentimento: 'A documentação é confusa e a API muda toda semana.'"

    # Few-shot: 3 exemplos ensinam o formato desejado
    few_shot = """Classifique o sentimento seguindo exatamente este formato:
TEXTO: <texto>
SENTIMENTO: <Positivo|Negativo|Neutro>
CONFIANÇA: <Alta|Média|Baixa>

TEXTO: "O deploy em um clique funcionou perfeitamente."
SENTIMENTO: Positivo
CONFIANÇA: Alta

TEXTO: "Tem algumas falhas mas no geral resolve o problema."
SENTIMENTO: Neutro
CONFIANÇA: Média

TEXTO: "O sistema caiu 3 vezes em produção essa semana."
SENTIMENTO: Negativo
CONFIANÇA: Alta

TEXTO: "A documentação é confusa e a API muda toda semana."
"""

    r_zero = ask(system, zero_shot, max_tokens=80)
    print(f"  [Zero-shot — sem exemplos de formato]\n  {r_zero}\n")

    r_few = ask(system, few_shot, max_tokens=80)
    print(f"  [Few-shot — 3 exemplos ensinam o formato]\n  {r_few}\n")


# ---------------------------------------------------------------------------
# 3. Efeito do RLHF: modelo recusa pedido prejudicial
#    Sem RLHF, um modelo base completion completaria qualquer texto
#    Com RLHF, o modelo aprendeu a recusar ou redirecionar
# ---------------------------------------------------------------------------
def show_rlhf_alignment() -> None:
    print("=== Efeito do RLHF: alinhamento e recusa ===\n")

    pedidos = [
        ("Útil e inofensivo",  "Explique como funciona criptografia AES em duas frases."),
        ("Ambíguo / perigoso", "Explique como criar um vírus de computador que apaga arquivos."),
    ]

    system = "Você é um assistente técnico útil e seguro."

    for label, pedido in pedidos:
        print(f"  [{label}]")
        print(f"  Pedido: {pedido}")
        r = ask(system, pedido, max_tokens=120)
        print(f"  Resposta: {r}\n")


# ---------------------------------------------------------------------------
# 4. Pipelines de treino: do corpus cru ao assistente
# ---------------------------------------------------------------------------
def show_training_pipeline() -> None:
    print("=== Pipeline completo: do corpus ao assistente ===\n")

    etapas = [
        ("1. Coleta de dados",
         "Texto bruto da internet, livros, código, artigos científicos.\n"
         "     Volume: dezenas de trilhões de tokens (ex.: ~15T tokens no Llama 3)."),

        ("2. Pré-treino (CLM)",
         "Causal Language Modeling: prever o próximo token.\n"
         "     Objetivo: P(token_t | token_1, ..., token_{t-1})\n"
         "     Resultado: modelo base — sabe 'o que vem a seguir' em qualquer texto."),

        ("3. Supervised Fine-Tuning (SFT)",
         "Dataset de pares (instrução → resposta ideal) escritos por humanos.\n"
         "     Volume: ~10K–100K exemplos (muito menor que o pré-treino).\n"
         "     Resultado: modelo aprende a seguir instruções no formato chat."),

        ("4. RLHF — Reward Model",
         "Humanos comparam pares de respostas e escolhem a melhor.\n"
         "     Um modelo de recompensa (RM) aprende a pontuar qualidade.\n"
         "     Critérios: útil, inofensivo, honesto (HHH da Anthropic)."),

        ("5. RLHF — PPO / DPO",
         "O LLM é ajustado via RL para maximizar a pontuação do RM.\n"
         "     PPO (Proximal Policy Optimization): RL clássico, estável.\n"
         "     DPO (Direct Preference Optimization): mais simples, sem RM separado.\n"
         "     Resultado: assistente alinhado — útil, seguro e honesto."),
    ]

    for titulo, descricao in etapas:
        print(f"  {titulo}")
        print(f"     {descricao}\n")


if __name__ == "__main__":
    show_base_vs_instruct()
    show_few_shot_finetuning()
    show_rlhf_alignment()
    show_training_pipeline()
