import os
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.core.chroma_db import ChromaDB


class ChunkDocs:
    def __init__(self, relative_directory_files: str):
        self._relative_directory_files = relative_directory_files
        self._absolute_directory = os.path.abspath(relative_directory_files)

    def _list_markdown_files(self):
        return [
            os.path.join(self._absolute_directory, f)
            for f in os.listdir(self._absolute_directory)
            if os.path.isfile(os.path.join(self._absolute_directory, f))
            and f.endswith(".md")
        ]

    def list_files(self) -> list[str]:
        return sorted(os.path.basename(f) for f in self._list_markdown_files())

    def _load_markdown_content(self, doc: str):
        loader = UnstructuredMarkdownLoader(doc)
        docs = loader.load()

        return docs

    def _chunk_document(self, data):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=200
        )
        splits = text_splitter.split_documents(data)
        return splits

    def chunk_md_documents(self, selected_files: list[str] | None = None) -> int:
        chroma_db = ChromaDB()

        md_files = self._list_markdown_files()
        if selected_files is not None:
            md_files = [f for f in md_files if os.path.basename(f) in selected_files]

        total_chunks = 0
        for file_path in md_files:
            file_name = os.path.basename(file_path)
            data = self._load_markdown_content(file_path)
            chunked_documents = self._chunk_document(data)

            for i, chunk in enumerate(chunked_documents):
                chroma_db.add_chunked_doc(
                    doc_content=chunk.page_content,
                    metadata={"source": file_name, "chunk_id": i},
                    doc_id=f"{file_name}_chunk_{i}",
                )

            total_chunks += len(chunked_documents)
            print("=" * 64)
            print(f"Doc: {file_name}.")
            print(f"Chunks added: {len(chunked_documents)}")
            print("\n")

        return total_chunks


if __name__ == "__main__":
    chunk_docs = ChunkDocs("app/rag/docs")
    chunk_docs.chunk_md_documents()
