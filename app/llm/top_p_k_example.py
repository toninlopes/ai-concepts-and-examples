"""
Exemplo prático: Top-k e Top-p (nucleus sampling).
Simula o processo de filtragem de tokens candidatos e demonstra
o efeito de cada estratégia na geração — sem chamada de API,
pois Claude não expõe top_k/top_p diretamente no endpoint de mensagens.
"""

import numpy as np

np.random.seed(7)

# Vocabulário hipotético com logits para a posição seguinte
# (imagine: "O céu é ___")
VOCAB = [
    ("azul",        4.2),
    ("lindo",       3.8),
    ("enorme",      3.1),
    ("cinza",       2.9),
    ("claro",       2.5),
    ("estrelado",   2.1),
    ("nublado",     1.8),
    ("vermelho",    1.2),
    ("quente",      0.9),
    ("invisível",   0.3),
    ("comestível", -0.5),
    ("JSON",       -1.2),
]

TEMPERATURE = 0.8


def softmax(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled = logits / temp
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


def show_base_distribution() -> None:
    tokens = [t for t, _ in VOCAB]
    logits = np.array([l for _, l in VOCAB])
    probs  = softmax(logits, TEMPERATURE)

    print(f"=== Distribuição base  (temperature={TEMPERATURE}) ===\n")
    print(f"  {'Token':>12}  {'Logit':>6}  {'Prob':>7}  {'Prob acum.':>10}")
    print(f"  {'-'*42}")
    cum = 0.0
    for tok, logit, prob in zip(tokens, logits, probs):
        cum += prob
        bar = "█" * int(prob * 60)
        print(f"  {tok:>12}  {logit:>6.1f}  {prob:>6.1%}  {cum:>9.1%}  {bar}")
    print()


def show_top_k(k: int) -> None:
    tokens = [t for t, _ in VOCAB]
    logits = np.array([l for _, l in VOCAB])
    probs  = softmax(logits, TEMPERATURE)

    # Seleciona os k maiores
    top_k_idx = np.argsort(probs)[::-1][:k]
    mask = np.zeros(len(probs))
    mask[top_k_idx] = 1

    filtered = probs * mask
    renorm   = filtered / filtered.sum()

    print(f"=== Top-k  (k={k}) ===\n")
    print(f"  Mantém os {k} tokens mais prováveis, zera o resto, renormaliza.\n")
    print(f"  {'Token':>12}  {'Prob orig':>9}  {'Após top-k':>10}  Status")
    print(f"  {'-'*50}")
    for i, (tok, orig, new) in enumerate(zip(tokens, probs, renorm)):
        status = "✓ mantido" if mask[i] else "✗ cortado"
        print(f"  {tok:>12}  {orig:>8.1%}  {new:>9.1%}  {status}")

    sampled = tokens[np.random.choice(len(tokens), p=renorm)]
    print(f"\n  Token amostrado: '{sampled}'\n")


def show_top_p(p: float) -> None:
    tokens = [t for t, _ in VOCAB]
    logits = np.array([l for _, l in VOCAB])
    probs  = softmax(logits, TEMPERATURE)

    # Ordena por probabilidade decrescente e acumula até >= p
    sorted_idx  = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cumsum       = np.cumsum(sorted_probs)

    # Mantém tokens até a probabilidade acumulada ultrapassar p
    cutoff = np.searchsorted(cumsum, p) + 1
    kept_idx = sorted_idx[:cutoff]

    mask   = np.zeros(len(probs))
    mask[kept_idx] = 1
    filtered = probs * mask
    renorm   = filtered / filtered.sum()

    print(f"=== Top-p / Nucleus Sampling  (p={p}) ===\n")
    print(f"  Mantém o menor conjunto de tokens cuja prob. acumulada >= {p:.0%}.\n")
    print(f"  {'Token':>12}  {'Prob orig':>9}  {'Prob acum':>9}  {'Após top-p':>10}  Status")
    print(f"  {'-'*60}")
    cum = 0.0
    for i in sorted_idx:
        cum += probs[i]
        status = "✓ mantido" if mask[i] else "✗ cortado"
        new = renorm[i]
        print(f"  {tokens[i]:>12}  {probs[i]:>8.1%}  {cum:>8.1%}  {new:>9.1%}  {status}")

    sampled = tokens[np.random.choice(len(tokens), p=renorm)]
    print(f"\n  Token amostrado: '{sampled}'\n")


def show_comparison() -> None:
    print("=== Comparação: temperatura vs. top-k vs. top-p ===\n")
    rows = [
        ("Temperatura",  "Reduz/amplia todas as probs proporcionalmente", "Tokens improváveis nunca são zerados"),
        ("Top-k fixo",   "Garante exatamente k candidatos sempre",         "k=10 num contexto simples inclui lixo;\n"
                                                                            "                                        k=10 num contexto ambíguo exclui boas opções"),
        ("Top-p (nucleus)", "Adapta o número de candidatos ao contexto",  "Contexto claro → poucos tokens;\n"
                                                                            "                                        contexto ambíguo → mais tokens"),
    ]
    print(f"  {'Estratégia':20}  {'O que faz':44}  {'Limitação'}")
    print(f"  {'-'*100}")
    for name, what, limit in rows:
        print(f"  {name:20}  {what:44}  {limit}")
    print()
    print("  Na prática: top-p é preferido por ser adaptativo.")
    print("  Combinação comum em produção: temperature=0.7 + top_p=0.9")
    print()


if __name__ == "__main__":
    show_base_distribution()
    show_top_k(k=5)
    show_top_p(p=0.90)
    show_comparison()
