import pytest
from unittest.mock import MagicMock, patch, call
from langchain_core.documents import Document

from app.rag.core.chunk_docs import ChunkDocs


@pytest.fixture
def docs_dir(tmp_path):
    (tmp_path / "doc_a.md").write_text("# Title A\n" + "Word " * 120)
    (tmp_path / "doc_b.md").write_text("# Title B\n" + "Word " * 120)
    (tmp_path / "notes.txt").write_text("not markdown")
    return tmp_path


@pytest.fixture
def mock_loader():
    with patch("app.rag.core.chunk_docs.UnstructuredMarkdownLoader") as mock:
        mock.return_value.load.return_value = [
            Document(page_content="Word " * 120)
        ]
        yield mock


@pytest.fixture
def mock_chroma():
    with patch("app.rag.core.chunk_docs.ChromaDB") as mock:
        yield mock.return_value


class TestListFiles:
    def test_returns_only_md_filenames(self, docs_dir):
        cd = ChunkDocs(str(docs_dir))
        assert cd.list_files() == ["doc_a.md", "doc_b.md"]

    def test_result_is_sorted(self, tmp_path):
        (tmp_path / "z.md").write_text("")
        (tmp_path / "a.md").write_text("")
        cd = ChunkDocs(str(tmp_path))
        assert cd.list_files() == ["a.md", "z.md"]

    def test_ignores_non_md_files(self, docs_dir):
        cd = ChunkDocs(str(docs_dir))
        assert "notes.txt" not in cd.list_files()

    def test_empty_directory(self, tmp_path):
        cd = ChunkDocs(str(tmp_path))
        assert cd.list_files() == []


class TestChunkMdDocuments:
    def test_processes_all_md_files(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        cd.chunk_md_documents()
        assert mock_loader.call_count == 2

    def test_filters_to_selected_files(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        cd.chunk_md_documents(selected_files=["doc_a.md"])

        assert mock_loader.call_count == 1
        called_path = mock_loader.call_args[0][0]
        assert called_path.endswith("doc_a.md")

    def test_selected_files_excludes_others(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        cd.chunk_md_documents(selected_files=["doc_a.md"])

        all_called_paths = [c[0][0] for c in mock_loader.call_args_list]
        assert not any(p.endswith("doc_b.md") for p in all_called_paths)

    def test_returns_total_chunk_count(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        total = cd.chunk_md_documents()
        assert total > 0

    def test_empty_selection_processes_nothing(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        total = cd.chunk_md_documents(selected_files=[])

        assert total == 0
        mock_loader.assert_not_called()

    def test_stores_each_chunk_in_chroma(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        total = cd.chunk_md_documents(selected_files=["doc_a.md"])

        assert mock_chroma.add_chunked_doc.call_count == total

    def test_chunk_metadata_contains_source_and_chunk_id(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        cd.chunk_md_documents(selected_files=["doc_a.md"])

        first_call = mock_chroma.add_chunked_doc.call_args_list[0]
        metadata = first_call.kwargs["metadata"]
        assert metadata["source"] == "doc_a.md"
        assert metadata["chunk_id"] == 0

    def test_chunk_id_format(self, docs_dir, mock_loader, mock_chroma):
        cd = ChunkDocs(str(docs_dir))
        cd.chunk_md_documents(selected_files=["doc_a.md"])

        first_call = mock_chroma.add_chunked_doc.call_args_list[0]
        doc_id = first_call.kwargs["doc_id"]
        assert doc_id == "doc_a.md_chunk_0"
