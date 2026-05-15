import pytest
from unittest.mock import MagicMock, patch

from app.rag.core.llm_connection import LLMConnection


@pytest.fixture
def mock_ollama_client():
    with patch("app.rag.core.llm_connection.Client") as mock:
        yield mock


@pytest.fixture
def mock_chroma_db():
    with patch("app.rag.core.llm_connection.ChromaDB") as mock_class:
        instance = mock_class.return_value
        instance.query_chunks.return_value = {"documents": [["relevant chunk"]]}
        yield instance


class TestInit:
    def test_uses_ollama_host_env_var(self, monkeypatch, mock_ollama_client, mock_chroma_db):
        monkeypatch.setenv("OLLAMA_HOST", "http://myollama:11434")
        LLMConnection(model_name="llama3.2", role="user")
        mock_ollama_client.assert_called_once_with(host="http://myollama:11434")

    def test_defaults_to_localhost(self, monkeypatch, mock_ollama_client, mock_chroma_db):
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        LLMConnection(model_name="llama3.2", role="user")
        mock_ollama_client.assert_called_once_with(host="http://localhost:11434")


class TestAsk:
    def test_calls_client_chat_with_correct_model(self, mock_ollama_client, mock_chroma_db):
        llm = LLMConnection(model_name="llama3.2", role="user")
        llm.ask("test question")

        mock_ollama_client.return_value.chat.assert_called_once()
        assert mock_ollama_client.return_value.chat.call_args.kwargs["model"] == "llama3.2"

    def test_calls_client_chat_with_correct_role(self, mock_ollama_client, mock_chroma_db):
        llm = LLMConnection(model_name="llama3.2", role="user")
        llm.ask("test question")

        messages = mock_ollama_client.return_value.chat.call_args.kwargs["messages"]
        assert messages[0]["role"] == "user"

    def test_prompt_includes_rag_context(self, mock_ollama_client, mock_chroma_db):
        mock_chroma_db.query_chunks.return_value = {"documents": [["important context"]]}
        llm = LLMConnection(model_name="llama3.2", role="user")
        llm.ask("my question")

        messages = mock_ollama_client.return_value.chat.call_args.kwargs["messages"]
        assert "important context" in messages[0]["content"]

    def test_prompt_includes_user_question(self, mock_ollama_client, mock_chroma_db):
        llm = LLMConnection(model_name="llama3.2", role="user")
        llm.ask("what is RAG?")

        messages = mock_ollama_client.return_value.chat.call_args.kwargs["messages"]
        assert "what is RAG?" in messages[0]["content"]

    def test_queries_chroma_with_the_prompt(self, mock_ollama_client, mock_chroma_db):
        llm = LLMConnection(model_name="llama3.2", role="user")
        llm.ask("search this text")

        mock_chroma_db.query_chunks.assert_called_once_with("search this text", n_results=5)

    def test_handles_empty_chroma_results(self, mock_ollama_client, mock_chroma_db):
        mock_chroma_db.query_chunks.return_value = {"documents": []}
        llm = LLMConnection(model_name="llama3.2", role="user")
        llm.ask("question with no context")

        mock_ollama_client.return_value.chat.assert_called_once()

    def test_returns_ollama_response(self, mock_ollama_client, mock_chroma_db):
        mock_response = MagicMock()
        mock_ollama_client.return_value.chat.return_value = mock_response

        llm = LLMConnection(model_name="llama3.2", role="user")
        result = llm.ask("any question")

        assert result is mock_response
