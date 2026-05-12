import io

from pypdf import PdfReader

from app.core.logger import logger


class PDFService:
    """Service for handling PDF reading and text extraction."""

    def extract_text(self, file_content: bytes) -> list[tuple[int, str]]:
        """Extracts text page-by-page from PDF binary data.

        Returns a list of tuples containing (page_number_1_indexed, text).
        """
        try:
            reader = PdfReader(io.BytesIO(file_content))
            pages_text: list[tuple[int, str]] = []

            for idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                clean_text = text.strip()
                if clean_text:
                    pages_text.append((idx + 1, clean_text))

            if not pages_text:
                raise ValueError("The uploaded PDF does not contain extractable text.")

            return pages_text
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e!s}")
            raise ValueError(f"Failed to process PDF file: {e!s}")
