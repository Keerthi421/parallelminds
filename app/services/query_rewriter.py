from openai import OpenAI

from app.core.config import settings
from app.core.logger import logger
from app.core.prompts import QUERY_REWRITER_SYSTEM_PROMPT


class QueryRewriter:
    """Service to optimize user queries for search/retrieval using OpenAI."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY or "dummy-key")
        self.model = settings.OPENAI_MODEL

    def rewrite(self, question: str) -> str:
        """Rewrites a vague user query into a search-optimized query."""
        if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY == "dummy-key":
            raise ValueError("OpenAI API key is not configured.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": QUERY_REWRITER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Query to rewrite: {question}"},
                ],
                temperature=0.0,
            )
            rewritten = response.choices[0].message.content
            if rewritten:
                return rewritten.strip()
            return question
        except Exception as e:
            logger.error(f"Error in QueryRewriter: {e!s}")
            return question
