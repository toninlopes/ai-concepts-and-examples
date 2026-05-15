import streamlit as st

st.set_page_config(page_title="RAG", layout="wide")

pg = st.navigation(
    [
        st.Page("page/chunk.py", title="Chunk Docs", icon=":material/database:"),
        st.Page("page/chat.py", title="Chat", icon=":material/chat:"),
    ]
)
pg.run()
