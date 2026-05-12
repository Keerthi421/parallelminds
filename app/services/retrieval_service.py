from typing import Any

from app.core.logger import logger
from app.database.chroma_client import db_manager


class RetrievalService:
    """Service for performing semantic search and document retrieval."""

    def __init__(self) -> None:
        self.collection = db_manager.get_collection()

    def retrieve_relevant_chunks(
        self, query_embedding: list[float], n_results: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieves top n_results chunks similar to the query embedding."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding], n_results=n_results
            )

            retrieved_chunks = []
            if results and results.get("documents") and results["documents"][0]:
                docs = results["documents"][0]
                metas = results.get("metadatas", [[]])[0]

                for idx, doc in enumerate(docs):
                    meta = metas[idx] if idx < len(metas) else {}
                    retrieved_chunks.append({"text": doc, "metadata": meta})
            return retrieved_chunks
        except Exception as e:
            logger.error(f"Error querying ChromaDB: {e!s}")
            raise RuntimeError(f"Database query failed: {e!s}")
