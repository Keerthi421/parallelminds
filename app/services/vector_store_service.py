from typing import Any

from app.core.logger import logger
from app.database.chroma_client import db_manager


class VectorStoreService:
    """Service to interface with ChromaDB for storing document vectors."""

    def __init__(self) -> None:
        self.collection = db_manager.get_collection()

    def store_chunks(
        self,
        document_id: str,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """Stores document chunks and their embeddings into ChromaDB collection."""
        ids = [f"{document_id}_{idx}" for idx in range(len(chunks))]
        documents = [chunk["text"] for chunk in chunks]

        metadatas = []
        for chunk in chunks:
            meta = chunk["metadata"].copy()
            meta["document_id"] = document_id
            metadatas.append(meta)

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(
                f"Successfully stored {len(chunks)} chunks "
                f"for document {document_id}"
            )
        except Exception as e:
            logger.error(f"Error storing chunks in ChromaDB: {e!s}")
            raise RuntimeError(f"Database insertion failed: {e!s}")
