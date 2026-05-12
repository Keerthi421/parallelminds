import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core.config import settings
from app.core.logger import logger
from app.models.response_models import UploadResponse
from app.services.chunk_service import ChunkService
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import PDFService
from app.services.vector_store_service import VectorStoreService

router = APIRouter()

pdf_service = PDFService()
chunk_service = ChunkService()
embedding_service = EmbeddingService()
vector_store_service = VectorStoreService()


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    """Uploads a PDF, chunks it, generates embeddings, and saves to Chroma."""
    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OpenAI API key is missing. Please set OPENAI_API_KEY.",
        )

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Only PDF files are supported.",
        )

    try:
        content = await file.read()
        pages_text = pdf_service.extract_text(content)
        chunks = chunk_service.create_chunks(pages_text, file.filename)

        texts = [chunk["text"] for chunk in chunks]
        embeddings = embedding_service.get_embeddings(texts)

        doc_id = str(uuid.uuid4())
        vector_store_service.store_chunks(doc_id, chunks, embeddings)

        return UploadResponse(
            message="Document uploaded successfully", document_id=doc_id
        )
    except ValueError as e:
        logger.error(f"Validation error during upload: {e!s}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during upload: {e!s}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the document: {e!s}",
        )
