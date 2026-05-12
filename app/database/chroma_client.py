import chromadb

from app.core.config import settings
from app.core.logger import logger


class ChromaClientManager:
    """Manages connection to the persistent ChromaDB database."""

    def __init__(self, path: str = settings.CHROMA_DB_PATH) -> None:
        logger.info(f"Initializing ChromaDB persistent client at: {path}")
        self.client = chromadb.PersistentClient(path=path)

    def get_collection(self, name: str = settings.CHROMA_COLLECTION_NAME):
        """Gets or creates the ChromaDB collection."""
        return self.client.get_or_create_collection(name=name)


# Instantiate default client manager
db_manager = ChromaClientManager()
