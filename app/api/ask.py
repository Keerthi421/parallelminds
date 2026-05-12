from fastapi import APIRouter, HTTPException, status

from app.core.config import settings
from app.core.logger import logger
from app.models.request_models import AskRequest
from app.models.response_models import AskResponse
from app.services.answer_service import AnswerService
from app.services.embedding_service import EmbeddingService
from app.services.query_rewriter import QueryRewriter
from app.services.retrieval_service import RetrievalService

router = APIRouter()

query_rewriter = QueryRewriter()
embedding_service = EmbeddingService()
retrieval_service = RetrievalService()
answer_service = AnswerService()


@router.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest) -> AskResponse:
    """Answers questions based on retrieved content with source citations."""
    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OpenAI API key is missing. Please set OPENAI_API_KEY.",
        )

    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    try:
        rewritten = query_rewriter.rewrite(question)
        logger.info(f"Original: '{question}' -> Rewritten: '{rewritten}'")

        embeddings = embedding_service.get_embeddings([rewritten])
        if not embeddings:
            raise ValueError("Could not generate query embedding.")

        chunks = retrieval_service.retrieve_relevant_chunks(embeddings[0], n_results=5)
        result = answer_service.generate_answer(rewritten, chunks)

        return AskResponse(answer=result["answer"], sources=result["sources"])
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Error handling question: {e!s}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing your question: {e!s}",
        )
