# AI Concepts

A hands-on study project covering AI concepts — LLMs, RAG, embeddings, and related topics.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) 24+
- [Docker Compose](https://docs.docker.com/compose/install/) v2+

## Starting the environment

```bash
# Build the Python image and start all services in the background
docker compose up -d --build
```

Services available after startup:

| Service | URL | Description |
|---|---|---|
| Ollama | http://localhost:11434 | Local LLM server |
| ChromaDB | http://localhost:8000 | Vector store for embeddings |

## Downloading a model in Ollama

```bash
# Models used by the application
docker exec ollama ollama pull qwen3.5:2b
docker exec ollama ollama pull llama3.2

# List locally available models
docker exec ollama ollama list
```

## Removing a model from Ollama

```bash
# Remove a specific model
docker exec ollama ollama rm qwen3.5:2b

# List models to confirm removal
docker exec ollama ollama list
```

## Running Python scripts

```bash
# Open an interactive shell in the application container
docker exec -it rag-app bash

# Or run a script directly
docker exec rag-app python app/llm/tokenization_example.py
```

## RAG Application (Streamlit)

The RAG application has a web interface built with Streamlit. To run it, execute:

```bash
docker exec -it rag-app python -m streamlit run app/rag/rag.py --server.address=0.0.0.0
```

Access at: **http://localhost:8501**

### Available pages

| Page | Description |
|---|---|
| Chunk Docs | Processes `.md` files from `app/rag/docs/`, splits them into chunks and stores them in ChromaDB |
| Chat | RAG chat interface — retrieves relevant chunks and sends context to Ollama |

### Usage flow

1. Make sure you have a model downloaded in Ollama (e.g. `qwen3.5:2b` or `llama3.2`)
2. Open the **Chunk Docs** page and click **Iniciar Chunking** to index the documents
3. Go to the **Chat** page and ask questions about the document contents

### Technical details

| Component | Detail |
|---|---|
| Embedding model | `neuralmind/bert-large-portuguese-cased` (HuggingFace via `sentence-transformers`) |
| Embedding function | `SentenceTransformerEmbeddingFunction` from the ChromaDB client |
| Chunk size | 500 characters with overlap of 200 |
| Text splitter | `RecursiveCharacterTextSplitter` (LangChain) |
| Loader | `UnstructuredMarkdownLoader` — processes `.md` files |
| Chunks per query (RAG) | 5 most relevant chunks injected into the prompt |
| ChromaDB collection | `my_chunks` |
| LLM backend | Ollama via `OLLAMA_HOST` (default: `http://localhost:11434`) |
| Available models | `qwen3.5:2b` (default) and `llama3.2` via Ollama |

### Useful RAG commands

```bash
# Check chunks stored in ChromaDB
docker exec rag-app python app/rag/core/chroma_db.py

# Test LLM connection via RAG
docker exec rag-app python app/rag/core/llm_connection.py

# Reprocess documents (without the interface)
docker exec rag-app python app/rag/core/chunk_docs.py
```

## Useful commands

```bash
# Check service status
docker compose ps

# Follow logs in real time
docker compose logs -f

# Stop all services (keeps volumes)
docker compose down

# Stop and remove volumes (deletes models and embeddings)
docker compose down -v

# Rebuild only the application image
docker compose build app
```

## Running tests

```bash
.venv/bin/pytest -v
```

Tests live alongside their source files (e.g. `chroma_db_test.py` next to `chroma_db.py`) and run automatically as a pre-commit hook — commits are blocked if any test fails.

## Project structure

```
.
├── app/
│   ├── llm/                        # LLM usage examples
│   │   └── LLM.md                  # Theory: Large Language Models
│   └── rag/
│       ├── core/
│       │   ├── chroma_db.py        # ChromaDB client + embedding model
│       │   ├── chroma_db_test.py   # Unit tests for ChromaDB
│       │   ├── chunk_docs.py       # Document loading and chunking
│       │   ├── chunk_docs_test.py  # Unit tests for chunking
│       │   ├── llm_connection.py   # Ollama connection + RAG query
│       │   └── llm_connection_test.py  # Unit tests for LLM connection
│       ├── docs/                   # .md files used as knowledge base
│       ├── page/
│       │   ├── chat.py             # RAG chat page
│       │   └── chunk.py            # Chunk management page
│       ├── rag.py                  # Streamlit app entrypoint
│       └── RAG.md                  # Theory: Retrieval-Augmented Generation
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## Data persistence

Data is kept in named Docker volumes:

- `ollama_data` — models downloaded by Ollama
- `chroma_data` — ChromaDB collections and embeddings

Volumes survive `docker compose down`. Use `docker compose down -v` only if you want to reset everything.
