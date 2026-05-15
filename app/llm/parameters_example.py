"""
Exemplo prático: o que são parâmetros em uma rede neural.
Constrói uma rede minúscula do zero com numpy para desmistificar
o que significa "um modelo com N parâmetros".
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Uma rede neural mínima: 1 camada oculta
# ---------------------------------------------------------------------------
# Arquitetura: entrada(2) → oculta(3) → saída(1)
#
#   W1: matriz de pesos  2×3  →  6  parâmetros
#   b1: vetor de bias    1×3  →  3  parâmetros
#   W2: matriz de pesos  3×1  →  3  parâmetros
#   b2: escalar de bias  1×1  →  1  parâmetro
#                               ───────────────
#                        total: 13 parâmetros

W1 = np.random.randn(2, 3) * 0.1  # pesos camada 1
b1 = np.zeros((1, 3))  # bias camada 1
W2 = np.random.randn(3, 1) * 0.1  # pesos camada 2
b2 = np.zeros((1, 1))  # bias camada 2


def count_params(*arrays: np.ndarray) -> int:
    return sum(a.size for a in arrays)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def forward(x: np.ndarray) -> np.ndarray:
    h = relu(x @ W1 + b1)
    return h @ W2 + b2


# ---------------------------------------------------------------------------
# 2. Contagem de parâmetros por camada (como fazemos com modelos reais)
# ---------------------------------------------------------------------------
def show_param_count() -> None:
    print("=== Contagem de parâmetros ===\n")
    layers = [
        ("W1 (pesos entrada→oculta)", W1),
        ("b1 (bias oculta)", b1),
        ("W2 (pesos oculta→saída)", W2),
        ("b2 (bias saída)", b2),
    ]
    total = 0
    for name, arr in layers:
        n = arr.size
        total += n
        print(f"  {name:35s} shape={str(arr.shape):10s}  params={n}")
    print(f"\n  {'TOTAL':35s} {'':10s}  params={total}")
    print()


# ---------------------------------------------------------------------------
# 3. Escala: quantos parâmetros têm os modelos reais?
# ---------------------------------------------------------------------------
def show_scale() -> None:
    print("=== Escala dos modelos reais ===\n")
    models = [
        ("Esta rede de exemplo", 13),
        ("BERT-base", 110_000_000),
        ("GPT-2", 1_500_000_000),
        ("GPT-3", 175_000_000_000),
        ("Llama 3 8B", 8_000_000_000),
        ("Llama 3 70B", 70_000_000_000),
        ("GPT-4 (estimado)", 1_800_000_000_000),
        ("Llama 3.1 405B", 405_000_000_000),
    ]
    for name, params in models:
        if params >= 1_000_000_000_000:
            label = f"{params / 1e12:.1f}T"
        elif params >= 1_000_000_000:
            label = f"{params / 1e9:.0f}B"
        elif params >= 1_000_000:
            label = f"{params / 1e6:.0f}M"
        else:
            label = str(params)
        bar = "█" * min(40, int(np.log10(max(params, 1)) * 3))
        print(f"  {name:30s} {label:8s}  {bar}")
    print()


# ---------------------------------------------------------------------------
# 4. O que muda quando um parâmetro é ajustado (gradiente simplificado)
# ---------------------------------------------------------------------------
def show_learning() -> None:
    print("=== Aprendizado: como um parâmetro muda ===\n")
    # Exemplo: prever que entrada [1, 0] → saída desejada 1.0
    x = np.array([[1.0, 0.0]])
    y_true = 1.0
    lr = 0.5

    print(f"  Entrada: {x.tolist()}   Alvo: {y_true}")
    print(f"  {'Iteração':>10}  {'Saída':>10}  {'Erro²':>10}  {'W1[0,0]':>12}")
    print(f"  {'-'*50}")

    w1_local = W1.copy()
    b1_local, w2_local, b2_local = b1.copy(), W2.copy(), b2.copy()

    for i in range(6):
        # forward
        h = relu(x @ w1_local + b1_local)
        y_pred = (h @ w2_local + b2_local)[0, 0]
        loss = (y_pred - y_true) ** 2

        print(f"  {i:>10}  {y_pred:>10.4f}  {loss:>10.4f}  {w1_local[0,0]:>12.6f}")

        # backward simplificado (gradiente manual na saída)
        d_pred = 2 * (y_pred - y_true)
        grad_w2 = h.T * d_pred
        grad_h = d_pred * w2_local.T
        grad_h_relu = grad_h * (h > 0)
        grad_w1 = x.T @ grad_h_relu

        w2_local -= lr * grad_w2
        w1_local -= lr * grad_w1

    print()
    print(
        "  Cada ajuste acima é o que acontece bilhões de vezes durante o pré-treino de um LLM."
    )
    print()


if __name__ == "__main__":
    show_param_count()
    show_scale()
    show_learning()
