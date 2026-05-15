import os
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# EMBEDDINGS_MODEL_NAME = "rufimelo/bert-large-portuguese-cased-sts"
EMBEDDINGS_MODEL_NAME = "neuralmind/bert-large-portuguese-cased"
CHUNKS_COLLECTION_NAME = "my_chunks"


class ChromaDB:

    def __init__(self):
        self._chroma_client = None
        self._chroma_collection = None

    @property
    def chroma_client(self):
        if self._chroma_client is None:
            host = os.environ.get("CHROMA_HOST", "localhost")
            port = int(os.environ.get("CHROMA_PORT", 8000))
            self._chroma_client = chromadb.HttpClient(host=host, port=port)
        return self._chroma_client

    @property
    def chroma_collection(self):
        if not self._chroma_collection:
            new_collection = None
            embedding_fn = SentenceTransformerEmbeddingFunction(
                model_name=EMBEDDINGS_MODEL_NAME
            )
            try:
                new_collection = self.chroma_client.get_collection(
                    name=CHUNKS_COLLECTION_NAME,
                    embedding_function=embedding_fn,
                )
            except:
                pass

            self._chroma_collection = (
                new_collection
                if new_collection
                else self.chroma_client.create_collection(
                    name=CHUNKS_COLLECTION_NAME,
                    embedding_function=embedding_fn,
                )
            )
            print(f"Collection {CHUNKS_COLLECTION_NAME} criada com sucesso!")
        return self._chroma_collection

    def check_chroma_connection(self):
        try:
            print(f"Heartbeat: {self.chroma_client.heartbeat()}")
            print(f"Version: {self.chroma_client.get_version()}")
        except Exception as e:
            print(f"Erro ao conectar com ChromaDB: {e}")

    def delete_collection(self, if_exists: bool = True):
        try:
            self.chroma_client.delete_collection(name=CHUNKS_COLLECTION_NAME)
            print(f"Collection '{CHUNKS_COLLECTION_NAME}' deletada com sucesso.")
        except Exception as e:
            print(f"Erro ao deletar coleção: {e}")

    def add_chunked_doc(self, doc_content: str, metadata: dict, doc_id: str):
        self.chroma_collection.add(
            documents=[doc_content],
            metadatas=[metadata],
            ids=[doc_id],
        )

    def get_all_chunks(self) -> dict | None:
        try:
            collection = self.chroma_client.get_collection(name=CHUNKS_COLLECTION_NAME)
            return collection.get()
        except Exception:
            return None

    def query_chunks(self, query: str, n_results: int = 5):
        results = self.chroma_collection.query(
            query_texts=[query],
            n_results=n_results,
        )
        return results


if __name__ == "__main__":
    chroma_db = ChromaDB()

    result = chroma_db.query_chunks("Qual é o valor da matrícula?")

    for doc_id, doc_content in zip(result["ids"][0], result["documents"][0]):
        print(f"Doc ID: {doc_id}")
        print(f"Content: {doc_content}")
        print("-" * 40)
