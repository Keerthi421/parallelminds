from typing import Any

from openai import OpenAI

from app.core.config import settings
from app.core.logger import logger
from app.core.prompts import ANSWER_GENERATION_SYSTEM_PROMPT


class AnswerService:
    """Service to generate citation-backed answers based on retrieved context."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY or "dummy-key")
        self.model = settings.OPENAI_MODEL

    def generate_answer(
        self, question: str, retrieved_chunks: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Generates a grounded answer with citations from retrieved chunks."""
        if not retrieved_chunks:
            return {
                "answer": (
                    "The uploaded documents do not contain enough information "
                    "to answer this question."
                ),
                "sources": [],
            }

        if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY == "dummy-key":
            raise ValueError("OpenAI API key is not configured.")

        context_parts = []
        for _idx, chunk in enumerate(retrieved_chunks):
            doc = chunk["metadata"].get("document", "unknown")
            page = chunk["metadata"].get("page", 0)
            context_parts.append(
                f"Source: {doc}, Page: {page}\nContent: {chunk['text']}"
            )

        context_text = "\n\n".join(context_parts)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": ANSWER_GENERATION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{context_text}\n\nQuestion: {question}",
                    },
                ],
                temperature=0.0,
            )
            answer = (response.choices[0].message.content or "").strip()

            sources = []
            seen_sources = set()

            insufficient_indicator = (
                "The uploaded documents do not contain enough information"
            )
            if insufficient_indicator.lower() in answer.lower():
                answer = (
                    "The uploaded documents do not contain enough information "
                    "to answer this question."
                )
            else:
                for chunk in retrieved_chunks:
                    doc = chunk["metadata"].get("document", "unknown")
                    page = chunk["metadata"].get("page", 0)
                    source_key = (doc, page)
                    if source_key not in seen_sources:
                        seen_sources.add(source_key)
                        sources.append({"document": doc, "page": page})

            return {"answer": answer, "sources": sources}
        except Exception as e:
            logger.error(f"Error in AnswerService: {e!s}")
            raise RuntimeError(f"Failed to generate answer: {e!s}")
