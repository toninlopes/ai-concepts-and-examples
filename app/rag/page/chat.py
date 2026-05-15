import streamlit as st
from app.rag.core.llm_connection import LLMConnection

st.title("Chat")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "waiting" not in st.session_state:
    st.session_state.waiting = False

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.waiting:
    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            llm = LLMConnection(model_name=st.session_state.selected_model, role="user")
            response = llm.ask(st.session_state.messages[-1]["content"])
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.message.content,
        }
    )
    st.session_state.waiting = False
    st.rerun()

col_model, _ = st.columns([1, 4])
with col_model:
    selected_model = st.selectbox(
        "Modelo",
        options=["qwen3.5:2b", "llama3.2"],
        index=0,
        disabled=st.session_state.waiting,
        label_visibility="collapsed",
    )
    st.session_state.selected_model = selected_model

prompt = st.chat_input("Digite sua mensagem...", disabled=st.session_state.waiting)

if prompt and not st.session_state.waiting:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.waiting = True
    st.rerun()
