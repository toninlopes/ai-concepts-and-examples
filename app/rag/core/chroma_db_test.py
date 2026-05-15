import pytest
from unittest.mock import MagicMock, patch

from app.rag.core.chroma_db import ChromaDB, CHUNKS_COLLECTION_NAME, EMBEDDINGS_MODEL_NAME


@pytest.fixture
def mock_http_client():
    with patch("chromadb.HttpClient") as mock:
        yield mock


@pytest.fixture
def mock_embedding_fn():
    with patch("app.rag.core.chroma_db.SentenceTransformerEmbeddingFunction") as mock:
        yield mock


class TestChromaClient:
    def test_uses_env_vars(self, monkeypatch, mock_http_client):
        monkeypatch.setenv("CHROMA_HOST", "myhost")
        monkeypatch.setenv("CHROMA_PORT", "9000")
        db = ChromaDB()
        _ = db.chroma_client
        mock_http_client.assert_called_once_with(host="myhost", port=9000)

    def test_defaults_to_localhost(self, monkeypatch, mock_http_client):
        monkeypatch.delenv("CHROMA_HOST", raising=False)
        monkeypatch.delenv("CHROMA_PORT", raising=False)
        db = ChromaDB()
        _ = db.chroma_client
        mock_http_client.assert_called_once_with(host="localhost", port=8000)

    def test_client_is_cached(self, mock_http_client):
        db = ChromaDB()
        _ = db.chroma_client
        _ = db.chroma_client
        mock_http_client.assert_called_once()


class TestChromaCollection:
    def test_creates_collection_when_missing(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_client.get_collection.side_effect = Exception("not found")

        db = ChromaDB()
        _ = db.chroma_collection

        mock_client.create_collection.assert_called_once_with(
            name=CHUNKS_COLLECTION_NAME,
            embedding_function=mock_embedding_fn.return_value,
        )

    def test_gets_existing_collection(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_collection = MagicMock()
        mock_client.get_collection.return_value = mock_collection

        db = ChromaDB()
        result = db.chroma_collection

        assert result is mock_collection
        mock_client.create_collection.assert_not_called()

    def test_collection_is_cached(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_client.get_collection.return_value = MagicMock()

        db = ChromaDB()
        _ = db.chroma_collection
        _ = db.chroma_collection

        mock_client.get_collection.assert_called_once()

    def test_embedding_fn_uses_correct_model(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_client.get_collection.return_value = MagicMock()

        db = ChromaDB()
        _ = db.chroma_collection

        mock_embedding_fn.assert_called_once_with(model_name=EMBEDDINGS_MODEL_NAME)


class TestAddChunkedDoc:
    def test_calls_collection_add_with_correct_args(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_collection = MagicMock()
        mock_client.get_collection.return_value = mock_collection

        db = ChromaDB()
        db.add_chunked_doc("some content", {"source": "file.md", "chunk_id": 0}, "file.md_chunk_0")

        mock_collection.add.assert_called_once_with(
            documents=["some content"],
            metadatas=[{"source": "file.md", "chunk_id": 0}],
            ids=["file.md_chunk_0"],
        )


class TestQueryChunks:
    def test_queries_with_correct_args(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"ids": [["id1"]], "documents": [["chunk text"]]}
        mock_client.get_collection.return_value = mock_collection

        db = ChromaDB()
        result = db.query_chunks("test query", n_results=3)

        mock_collection.query.assert_called_once_with(query_texts=["test query"], n_results=3)

    def test_returns_query_result(self, mock_http_client, mock_embedding_fn):
        mock_client = mock_http_client.return_value
        mock_collection = MagicMock()
        expected = {"ids": [["id1"]], "documents": [["chunk text"]]}
        mock_collection.query.return_value = expected
        mock_client.get_collection.return_value = mock_collection

        db = ChromaDB()
        result = db.query_chunks("test query")

        assert result == expected


class TestGetAllChunks:
    def test_returns_collection_data(self, mock_http_client):
        mock_client = mock_http_client.return_value
        mock_collection = MagicMock()
        mock_collection.get.return_value = {"ids": ["id1"], "documents": ["text"]}
        mock_client.get_collection.return_value = mock_collection

        db = ChromaDB()
        result = db.get_all_chunks()

        assert result == {"ids": ["id1"], "documents": ["text"]}

    def test_returns_none_on_error(self, mock_http_client):
        mock_client = mock_http_client.return_value
        mock_client.get_collection.side_effect = Exception("collection not found")

        db = ChromaDB()
        result = db.get_all_chunks()

        assert result is None


class TestDeleteCollection:
    def test_calls_delete_with_collection_name(self, mock_http_client):
        mock_client = mock_http_client.return_value

        db = ChromaDB()
        db.delete_collection()

        mock_client.delete_collection.assert_called_once_with(name=CHUNKS_COLLECTION_NAME)

    def test_handles_error_gracefully(self, mock_http_client):
        mock_client = mock_http_client.return_value
        mock_client.delete_collection.side_effect = Exception("failed")

        db = ChromaDB()
        db.delete_collection()  # must not raise
