# RAG — Retrieval-Augmented Generation

## 1. What it is and why it exists

LLMs are trained on a fixed dataset up to a cutoff date (*knowledge cutoff*). This creates two practical problems:

1. **Outdated knowledge** — the model is unaware of recent events.
2. **Missing private knowledge** — internal company documents, PDFs, wikis, etc. were never part of the training data.

RAG solves both problems without retraining the model: instead of "teaching" knowledge to the model, you **fetch it on demand** and inject it into the context at inference time.

```
User question
      │
      ▼
[Document search]  ←── Knowledge base (previously indexed)
      │
      ▼
Relevant context + Question  ──►  LLM  ──►  Grounded response
```

---

## 2. RAG vs. Alternatives

| Approach | When to use | Limitations |
|---|---|---|
| **Context stuffing** | Few small documents | Expensive, slow, limited by context size |
| **Fine-tuning** | Changing model *behavior* or *style* | Does not update knowledge reliably; expensive |
| **RAG** | Large or frequently changing knowledge bases | Quality depends on retrieval |
| **RAG + Fine-tuning** | Dynamic knowledge + custom behavior | Higher complexity |

> **Practical rule:** Fine-tuning changes *how* the model responds. RAG changes *what* the model knows.

---

## 3. Architecture — The 4 Stages

### 3.1 Indexing (offline)

Executed once (or periodically) to prepare the knowledge base:

```
Raw documents
      │
      ▼
[1. Cleaning and pre-processing]
      │
      ▼
[2. Chunking — splitting into pieces]
      │
      ▼
[3. Embedding — conversion to vectors]
      │
      ▼
[4. Storage in Vector Store]
```

### 3.2 Retrieval (online, per query)

```
User query
      │
      ▼
[Query embedding]
      │
      ▼
[Similarity search in Vector Store]
      │
      ▼
Top-K most relevant chunks
```

### 3.3 Augmentation

The retrieved chunks are formatted and inserted into the prompt:

```
SYSTEM: You are an assistant. Use only the context below to answer.

CONTEXT:
[chunk 1]
[chunk 2]
[chunk 3]

USER QUESTION:
[original query]
```

### 3.4 Generation

The LLM receives the augmented prompt and generates the response grounded in the documents.

---

## 4. Chunking — Splitting Documents

Chunking is the process of breaking large documents into smaller pieces. It is one of the most critical decisions in RAG: poorly chunked documents degrade retrieval quality regardless of the model used.

### 4.1 Strategies

#### Fixed-size chunking
Splits by a fixed number of tokens/characters, with overlap:

```
Document: [-----------------------------]
Chunk 1:  [========]
Chunk 2:       [========]   ← overlap ensures context at boundaries
Chunk 3:            [========]
```

- **Simple to implement**, but ignores the semantic structure of the text.
- Typical parameters: 256–1024 tokens, 10–20% overlap.

#### Recursive character splitting
Tries to split by natural separators in order of preference: `\n\n` → `\n` → `. ` → ` ` → character.

- Better respects the document structure.
- Default in LangChain (`RecursiveCharacterTextSplitter`).

#### Semantic chunking
Generates sentence embeddings and splits where **similarity drops** between consecutive sentences — i.e., where there is a topic change.

- Produces semantically cohesive chunks.
- More computationally expensive.

#### Document-aware chunking
Uses the native document structure:
- **Markdown** → splits by headings (`#`, `##`)
- **PDF** → splits by pages or sections
- **Code** → splits by functions/classes

### 4.2 Hierarchical (Parent-Child) Chunking

Indexes small chunks for **precise retrieval**, but retrieves the parent chunk (larger) for **rich context**:

```
Document
├── Parent chunk A (512 tokens) — stored, not directly indexed
│   ├── Child chunk A1 (128 tokens) — indexed ← search finds here
│   └── Child chunk A2 (128 tokens) — indexed
└── Parent chunk B
    ├── Child chunk B1 — indexed
    └── Child chunk B2 — indexed

When B1 is found → returns Parent chunk B to the LLM
```

---

## 5. Embeddings — Semantic Representation

Embeddings convert text into high-dimensional numerical vectors (typically 768–3072 dimensions) where **semantically similar texts are close in vector space**.

### 5.1 How they work

```
"The cat climbed onto the roof"  →  [0.23, -0.81, 0.45, ...]  (1536-dim vector)
"The feline scaled the rooftop"  →  [0.25, -0.79, 0.43, ...]  ← very close!
"Honey cake recipe"              →  [-0.62, 0.31, -0.55, ...]  ← distant
```

Proximity is measured by **cosine similarity** (or Euclidean distance):

```
similarity = cos(θ) = (A · B) / (|A| × |B|)

Result: -1 (opposite) to 1 (identical)
```

### 5.2 Popular Embedding Models

| Model | Dimensions | Context | Use |
|---|---|---|---|
| `text-embedding-3-small` (OpenAI) | 1536 | 8191 tokens | Cheap, good general performance |
| `text-embedding-3-large` (OpenAI) | 3072 | 8191 tokens | Best quality |
| `nomic-embed-text` (local) | 768 | 8192 tokens | Open source, runs locally |
| `mxbai-embed-large` (local) | 1024 | 512 tokens | High quality, open source |

> **Important:** The embedding model used during **indexing** must be the same one used at **query time**. Vectors from different models are not comparable.

### 5.3 Vector Stores

Databases optimized for similarity search (ANN — Approximate Nearest Neighbor):

| Vector Store | Type | Highlight |
|---|---|---|
| **Chroma** | Local/embedded | Ideal for prototyping |
| **FAISS** (Meta) | Local/library | Very fast, no server needed |
| **Pinecone** | Managed cloud | Scales without configuration |
| **Weaviate** | Self-hosted/Cloud | Hybrid search (vector + keyword) |
| **pgvector** | PostgreSQL ext. | Integrates with existing relational DB |
| **Qdrant** | Self-hosted/Cloud | High performance, open source |

---

## 6. Search Types

### 6.1 Dense Retrieval (semantic)
Uses embeddings — finds **semantically similar** documents even with different words.
- **Good at:** synonyms, paraphrases, conceptual questions.
- **Bad at:** exact technical terms, acronyms, proper nouns.

### 6.2 Sparse Retrieval (keyword — BM25/TF-IDF)
Traditional term-matching search.
- **Good at:** exact terms, IDs, code, product names.
- **Bad at:** semantic variations.

### 6.3 Hybrid Search
Combines dense + sparse with a weighted score:

```
final_score = α × semantic_score + (1 - α) × keyword_score
```

This is the recommended standard for production. Tools like Weaviate and Elasticsearch support it natively.

---

## 7. Advanced Variations

### 7.1 HyDE — Hypothetical Document Embeddings
Instead of embedding the query directly, asks the LLM to **generate a hypothetical document** that would answer the question, and embeds that document:

```
Query: "How does attention work in transformers?"
           │
           ▼
    LLM generates detailed hypothetical response
           │
           ▼
    Embedding of hypothetical response
           │
           ▼
    Vector Store search (more precise)
```

**Why it works:** queries are short; documents are long. The embedding space is optimized for documents, so a "query that looks like a document" finds better matches.

---

### 7.2 Reranking
Adds a **re-ordering** step after the initial retrieval:

```
Query → Initial retrieval (Top-20) → Reranker → Top-3 for the LLM
```

The reranker is a cross-encoder model that evaluates the relevance of each (query, chunk) pair more precisely than the embedding, but is slower — so it is only applied to already-filtered candidates.

Popular models: `cross-encoder/ms-marco-MiniLM-L-6-v2`, `Cohere Rerank`.

---

### 7.3 RAG-Fusion
Uses **multiple query variations** (generated by LLM) and merges results with RRF (Reciprocal Rank Fusion):

```
Original query
      │
      ▼
LLM generates 3-5 alternative queries
      │
      ├── Query 1 → retrieval → [doc A, doc C, doc F]
      ├── Query 2 → retrieval → [doc A, doc B, doc D]
      └── Query 3 → retrieval → [doc C, doc E, doc F]
                                         │
                                         ▼
                              RRF combines and re-ranks
                                         │
                                         ▼
                              Top-K unique documents → LLM
```

**Benefit:** reduces the risk of missing relevant documents due to a suboptimal query formulation.

---

### 7.4 Self-RAG
The LLM **actively decides** when it needs to search, what to search for, and evaluates the quality of what was retrieved:

```
Query → LLM decides: "Do I need to search?"
              │
        Yes ──┤
              ▼
         Generates search query
              │
              ▼
         Retrieval
              │
              ▼
         LLM evaluates: "Is this chunk relevant?"
              │
         Yes ──┤
              ▼
         LLM generates response
              │
              ▼
         LLM evaluates: "Is my response supported by the context?"
```

Produces more reliable responses with less hallucination, but requires a model capable of self-evaluation.

---

### 7.5 Agentic RAG
The agent can execute **multiple rounds** of search, reformulate queries, search multiple sources, and synthesize:

```
Complex query
      │
      ▼
[Agent plans sub-questions]
      │
      ├── Search 1 → partial result
      ├── Search 2 → partial result   (iterative, based on previous results)
      └── Search 3 → partial result
                        │
                        ▼
               [Final synthesis by the LLM]
```

Ideal for questions requiring multiple reasoning steps or heterogeneous sources.

---

### 7.6 Corrective RAG (CRAG)
Evaluates the relevance of the retrieved documents. If relevance is low, triggers a **web search** as a fallback before generating the response.

---

## 8. Evaluation Metrics

### Retrieval
| Metric | What it measures |
|---|---|
| **Recall@K** | Of the relevant documents, how many are in the Top-K? |
| **Precision@K** | Of the returned Top-K, how many are relevant? |
| **MRR** (Mean Reciprocal Rank) | How early does the first relevant result appear? |

### Generation (based on context)
| Metric | What it measures |
|---|---|
| **Faithfulness** | Is the response supported by the context? (anti-hallucination) |
| **Answer Relevancy** | Does the response actually answer the question? |
| **Context Precision** | How much of the retrieved context is actually used? |
| **Context Recall** | Does the context contain everything needed to answer? |

Evaluation frameworks: **RAGAS**, **TruLens**, **DeepEval**.

---

## 9. Common Pitfalls

| Problem | Cause | Solution |
|---|---|---|
| Chunks without enough context | Size too small | Increase chunk size or use parent-child |
| Chunks with mixed content | Size too large | Reduce chunk size or use semantic chunking |
| Query does not find relevant docs | Weak query formulation | HyDE, RAG-Fusion, query expansion |
| Model ignores the context | Poorly formatted prompt | Explicitly instruct to use the context |
| Too many irrelevant docs in context | High Top-K without reranking | Add a reranker |
| High latency | Embeddings computed at query time | Embedding cache, async retrieval |

---

## 10. Minimal Stack to Get Started

```python
# Dependencies
# pip install langchain langchain-openai chromadb

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

# 1. Indexing
splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(chunks, embeddings)

# 2. Retrieval
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 3. Augmentation + Generation
prompt = ChatPromptTemplate.from_template("""
Use only the context below to answer.

Context: {context}

Question: {question}
""")

llm = ChatOpenAI(model="claude-sonnet-4-6")
chain = retriever | (lambda docs: {"context": docs, "question": query}) | prompt | llm
```

---

## References

- [Original RAG paper (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Self-RAG (Asai et al., 2023)](https://arxiv.org/abs/2310.11511)
- [HyDE (Gao et al., 2022)](https://arxiv.org/abs/2212.10496)
- [RAGAS — evaluation framework](https://docs.ragas.io)
- [LangChain RAG docs](https://python.langchain.com/docs/concepts/rag/)
