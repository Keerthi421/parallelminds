from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


class ChunkService:
    """Service to split page texts into smaller semantic chunks."""

    def __init__(self) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    def create_chunks(
        self, pages_text: list[tuple[int, str]], filename: str
    ) -> list[dict[str, Any]]:
        """Splits page text collections into chunks with metadata.

        Returns a list of dicts containing "text" and "metadata".
        """
        chunks: list[dict[str, Any]] = []
        for page_num, text in pages_text:
            splits = self.splitter.split_text(text)
            for split in splits:
                chunks.append(
                    {
                        "text": split,
                        "metadata": {"document": filename, "page": page_num},
                    }
                )
        return chunks
