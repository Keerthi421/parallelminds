from openai import OpenAI

from app.core.config import settings
from app.core.logger import logger


class EmbeddingService:
    """Service for generating vector embeddings via OpenAI API."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY or "dummy-key")
        self.model = settings.EMBEDDING_MODEL

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generates embedding vectors for a list of texts."""
        if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY == "dummy-key":
            raise ValueError("OpenAI API key is not configured.")

        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.model,
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"Error generating OpenAI embeddings: {e!s}")
            raise RuntimeError(f"OpenAI embedding generation failed: {e!s}")
