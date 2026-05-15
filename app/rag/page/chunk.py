import pandas as pd
import streamlit as st

from app.rag.core.chroma_db import ChromaDB
from app.rag.core.chunk_docs import ChunkDocs

DOCS_DIR = "app/rag/docs"

st.title("Chunk Docs")

chroma_db = ChromaDB()
chunk_docs = ChunkDocs(DOCS_DIR)

available_files = chunk_docs.list_files()

selected_files = st.multiselect(
    "Selecione os arquivos para chunking",
    options=available_files,
    default=available_files,
    placeholder="Escolha um ou mais arquivos...",
)

col1, col2 = st.columns(2)

with col1:
    if st.button("Limpar ChromaDB", use_container_width=True):
        chroma_db.delete_collection()
        st.success("Coleção deletada com sucesso!")
        st.rerun()

with col2:
    if st.button("Iniciar Chunking", type="primary", use_container_width=True):
        if not selected_files:
            st.warning("Selecione ao menos um arquivo antes de iniciar o chunking.")
        else:
            with st.spinner("Processando arquivos..."):
                total_chunks = chunk_docs.chunk_md_documents(selected_files=selected_files)
            st.success(
                f"{len(selected_files)} arquivo(s) processado(s) — {total_chunks} chunks armazenados."
            )
            st.rerun()

st.divider()
st.subheader("Dados armazenados")

data = chroma_db.get_all_chunks()

if data and data["ids"]:
    ids, documents, metadatas = data["ids"], data["documents"], data["metadatas"]
    st.caption(f"{len(ids)} chunks armazenados")
    df = pd.DataFrame(
        {
            "ID": ids,
            "Source": [m.get("source", "-") for m in metadatas],
            "Chunk": [m.get("chunk_id", "-") for m in metadatas],
            "Tamanho (chars)": [len(d) for d in documents],
            "Preview": [d[:100] + "..." if len(d) > 100 else d for d in documents],
        }
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("Nenhum chunk armazenado. Clique em 'Iniciar Chunking' para criar.")
