"""
Exemplo prático: Embeddings com sentence-transformers (all-MiniLM-L6-v2).
Demonstra:
  1. Anatomia de um vetor de embedding (shape, valores, norma)
  2. Similaridade cosseno: medir proximidade semântica entre textos
  3. Busca semântica: recuperar documentos por significado, não por palavra-chave
  4. Clustering semântico: textos similares agrupados automaticamente
  5. Analogia vetorial: rei - homem + mulher ≈ rainha
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # 384 dimensões, ~90MB, roda em CPU
model = SentenceTransformer(MODEL_NAME)

SEPARATOR = "─" * 64


def embed(texts: list[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # vetores já normalizados → produto interno == similaridade cosseno
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# 1. Anatomia de um embedding
# ---------------------------------------------------------------------------
def show_anatomy() -> None:
    print("=== 1. Anatomia de um embedding ===\n")

    texto = "Inteligência artificial transforma a indústria."
    v = embed([texto])[0]

    print(f"  Texto              : {texto!r}")
    print(f"  Shape              : {v.shape}  ({v.shape[0]} dimensões)")
    print(f"  Dtype              : {v.dtype}")
    print(f"  Min / Max          : {v.min():.4f} / {v.max():.4f}")
    print(f"  Norma L2           : {np.linalg.norm(v):.6f}  (normalizado → sempre 1.0)")
    print(f"  Primeiros 8 valores: {np.round(v[:8], 4).tolist()}")
    print()
    print("  Cada dimensão é um eixo abstrato aprendido durante o treino.")
    print("  Nenhuma dimensão tem significado isolado — é a combinação que importa.")
    print()


# ---------------------------------------------------------------------------
# 2. Similaridade cosseno entre pares
# ---------------------------------------------------------------------------
def show_similarity() -> None:
    print("=== 2. Similaridade cosseno entre pares ===\n")

    pares = [
        ("Gato dorme no sofá.",            "Felino descansa no divã.",         "paráfrase direta"),
        ("Gato dorme no sofá.",            "Cachorro late no quintal.",         "relacionado (animais)"),
        ("Gato dorme no sofá.",            "A bolsa de valores subiu 2%.",      "não relacionado"),
        ("Redes neurais aprendem dados.",  "Deep learning treina modelos.",     "paráfrase técnica"),
        ("Redes neurais aprendem dados.",  "A receita leva farinha e ovos.",    "não relacionado"),
        ("O banco quebrou ontem.",         "A margem do rio transbordou.",      "ambíguo — 'banco'"),
    ]

    todos = list({t for a, b, _ in pares for t in (a, b)})
    idx = {t: i for i, t in enumerate(todos)}
    vecs = embed(todos)

    print(f"  {'Texto A':42}  {'Texto B':42}  {'Sim':>6}  Relação")
    print(f"  {'-'*108}")
    for a, b, relacao in pares:
        sim = cosine_similarity(vecs[idx[a]], vecs[idx[b]])
        bar = "█" * int(sim * 25)
        print(f"  {a:42}  {b:42}  {sim:>6.3f}  {relacao}")
    print()
    print("  Similaridade cosseno vai de -1 (opostos) a 1 (idênticos).")
    print("  Textos semanticamente próximos ficam > 0.7 mesmo com palavras diferentes.")
    print()


# ---------------------------------------------------------------------------
# 3. Busca semântica
# ---------------------------------------------------------------------------
def show_semantic_search() -> None:
    print("=== 3. Busca semântica ===\n")

    documentos = [
        "Python é uma linguagem de programação de alto nível usada em ciência de dados.",
        "O café é uma bebida preparada a partir de grãos torrados da planta Coffea.",
        "Redes neurais artificiais são inspiradas no funcionamento do cérebro humano.",
        "O mercado de ações brasileiro é operado pela B3 em São Paulo.",
        "Transformers revolucionaram o processamento de linguagem natural em 2017.",
        "A fotossíntese converte luz solar em energia química nas plantas.",
        "LLMs como GPT e Claude são treinados em trilhões de tokens de texto.",
        "Juros compostos fazem o capital crescer exponencialmente ao longo do tempo.",
    ]

    consultas = [
        "Como funcionam modelos de linguagem?",
        "Dicas sobre investimentos e finanças.",
        "Linguagens de programação para IA.",
    ]

    todos = documentos + consultas
    vecs = embed(todos)
    doc_vecs = vecs[:len(documentos)]
    query_vecs = vecs[len(documentos):]

    for consulta, qvec in zip(consultas, query_vecs):
        sims = sorted(
            [(cosine_similarity(qvec, dvec), doc) for dvec, doc in zip(doc_vecs, documentos)],
            reverse=True,
        )
        print(f"  Consulta: {consulta!r}")
        print(f"  {'Rank':>4}  {'Sim':>6}  Documento")
        print(f"  {'-'*75}")
        for rank, (sim, doc) in enumerate(sims[:3], 1):
            print(f"  {rank:>4}  {sim:>6.3f}  {doc}")
        print()

    print("  Nota: a busca encontra documentos relevantes mesmo sem palavras em comum.")
    print()


# ---------------------------------------------------------------------------
# 4. Clustering semântico (k-means simplificado)
# ---------------------------------------------------------------------------
def show_clustering() -> None:
    print("=== 4. Clustering semântico ===\n")

    frases = [
        "Redes neurais profundas aprendem representações hierárquicas.",
        "GPT-4 foi treinado em trilhões de tokens.",
        "Fine-tuning adapta modelos a domínios específicos.",
        "O Ibovespa fechou em alta de 1,2% nesta sexta.",
        "Juros altos encarecem o crédito para empresas.",
        "Inflação corrói o poder de compra ao longo do tempo.",
        "O risoto leva caldo quente adicionado aos poucos.",
        "Temperar a carne antes de grelhar realça o sabor.",
        "A massa fresca deve descansar 30 minutos após sovar.",
    ]
    esperados = ["IA"] * 3 + ["Finanças"] * 3 + ["Culinária"] * 3
    nomes = {0: "IA", 1: "Finanças", 2: "Culinária"}

    vecs = embed(frases)
    centroides = vecs[[0, 3, 6]].copy()

    for _ in range(15):
        atrib = [int(np.argmax([cosine_similarity(v, c) for c in centroides])) for v in vecs]
        for k in range(3):
            membros = vecs[[i for i, a in enumerate(atrib) if a == k]]
            if len(membros):
                centroides[k] = membros.mean(axis=0)

    print(f"  {'Frase':55}  {'Predito':10}  {'Esperado':10}  OK?")
    print(f"  {'-'*85}")
    acertos = 0
    for frase, a, esp in zip(frases, atrib, esperados):
        pred = nomes[a]
        ok = "✓" if pred == esp else "✗"
        acertos += pred == esp
        print(f"  {frase[:53]:55}  {pred:10}  {esp:10}  {ok}")

    print(f"\n  Acurácia: {acertos}/{len(frases)} ({acertos/len(frases):.0%})")
    print("  Sem nenhuma label de treino — apenas proximidade geométrica no espaço vetorial.")
    print()


# ---------------------------------------------------------------------------
# 5. Analogia vetorial: rei - homem + mulher ≈ rainha
# ---------------------------------------------------------------------------
def show_analogy() -> None:
    print("=== 5. Analogia vetorial ===\n")

    print("  Ideia: se embeddings capturam semântica, então operações aritméticas")
    print("  sobre vetores deveriam preservar relações conceituais.\n")

    candidatos = ["rainha", "princesa", "rei", "homem", "mulher", "trono", "coroa", "nobre"]
    vecs_dict = {w: embed([w])[0] for w in ["rei", "homem", "mulher"] + candidatos}

    # rei - homem + mulher ≈ rainha
    alvo = vecs_dict["rei"] - vecs_dict["homem"] + vecs_dict["mulher"]
    alvo = alvo / np.linalg.norm(alvo)

    excluir = {"rei", "homem", "mulher"}
    resultados = sorted(
        [(cosine_similarity(alvo, vecs_dict[c]), c) for c in candidatos if c not in excluir],
        reverse=True,
    )

    print("  Operação: embed('rei') - embed('homem') + embed('mulher') = ?")
    print()
    print(f"  {'Rank':>4}  {'Sim':>6}  Token candidato")
    print(f"  {'-'*30}")
    for rank, (sim, word) in enumerate(resultados, 1):
        bar = "█" * int(sim * 30)
        print(f"  {rank:>4}  {sim:>6.3f}  {word:12}  {bar}")

    print()
    print("  Analogias funcionam melhor em modelos treinados em corpora maiores.")
    print("  Modelos menores como MiniLM capturam a direção, mas com menos precisão.")
    print()


if __name__ == "__main__":
    print(f"Modelo: {MODEL_NAME}\n")
    show_anatomy()
    print(SEPARATOR + "\n")
    show_similarity()
    print(SEPARATOR + "\n")
    show_semantic_search()
    print(SEPARATOR + "\n")
    show_clustering()
    print(SEPARATOR + "\n")
    show_analogy()
