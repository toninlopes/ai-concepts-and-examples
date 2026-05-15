"""
Exemplo prático de tokenização com tiktoken (biblioteca da OpenAI).
Demonstra como LLMs enxergam o texto antes de processá-lo.
"""

import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # encoding usado pelo GPT-4 e Claude


def tokenize(text: str) -> None:
    token_ids = enc.encode(text)
    tokens = [enc.decode([tid]) for tid in token_ids]

    print(f"Texto  : {text!r}")
    print(f"Tokens : {tokens}")
    print(f"IDs    : {token_ids}")
    print(f"Total  : {len(token_ids)} token(s)")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("1. Palavra simples vs. palavra rara/composta")
    print("=" * 60)
    tokenize("happy")       # 1 token
    tokenize("unhappy")     # 2 tokens: ["un", "happy"]
    tokenize("tokenization")  # pode ser 1 ou mais tokens

    print("=" * 60)
    print("2. Números — cada dígito pode virar um token separado")
    print("=" * 60)
    tokenize("2024")
    tokenize("12345678")

    print("=" * 60)
    print("3. Espaços e pontuação são parte do token")
    print("=" * 60)
    tokenize("Olá, mundo!")
    tokenize(" mundo")   # note o espaço antes — token diferente de "mundo"

    print("=" * 60)
    print("4. Código-fonte é tokenizado de forma compacta")
    print("=" * 60)
    tokenize("def hello_world():")
    tokenize("    return 42")

    print("=" * 60)
    print("5. Impacto prático: custo e context window")
    print("=" * 60)
    texto_longo = "RAG (Retrieval-Augmented Generation) combina busca semântica com LLMs."
    tokenize(texto_longo)

    print("=" * 60)
    print("6. Texto em português vs. inglês — eficiência de tokens")
    print("=" * 60)
    tokenize("The cat sat on the mat.")   # inglês — mais compacto
    tokenize("O gato sentou no tapete.")  # português — pode usar mais tokens
