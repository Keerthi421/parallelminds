from unittest.mock import MagicMock, patch

import pytest

from app.services.answer_service import AnswerService
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import PDFService
from app.services.query_rewriter import QueryRewriter


def test_pdf_service_empty():
    """Tests that PDFService handles invalid/empty files by raising ValueError."""
    pdf_service = PDFService()
    with pytest.raises(ValueError, match="Failed to process PDF file"):
        pdf_service.extract_text(b"")


def test_pdf_service_invalid_content():
    """Tests that PDFService handles invalid PDF content."""
    pdf_service = PDFService()
    with pytest.raises(ValueError, match="Failed to process PDF file"):
        pdf_service.extract_text(b"not a pdf content")


@patch("app.services.query_rewriter.OpenAI")
def test_query_rewriter_success(mock_openai_class):
    """Tests that QueryRewriter successfully contacts OpenAI to rewrite a query."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client

    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="optimized search text"))]
    mock_client.chat.completions.create.return_value = mock_resp

    with patch("app.services.query_rewriter.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.OPENAI_MODEL = "gpt-4o-mini"

        rewriter = QueryRewriter()
        res = rewriter.rewrite("tell me about it")
        assert res == "optimized search text"


def test_answer_service_no_chunks():
    """Tests that AnswerService handles empty contexts by returning a failure string."""
    ans_service = AnswerService()
    res = ans_service.generate_answer("query", [])
    assert "do not contain enough information" in res["answer"]
    assert res["sources"] == []


@patch("app.services.answer_service.OpenAI")
def test_answer_service_not_found(mock_openai_class):
    """Tests that AnswerService reformats LLM not found responses exactly."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="The uploaded documents do not contain enough information."
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    with patch("app.services.answer_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        ans_service = AnswerService()
        chunks = [{"text": "text", "metadata": {"document": "d.pdf", "page": 1}}]
        res = ans_service.generate_answer("query", chunks)
        assert (
            res["answer"]
            == "The uploaded documents do not contain enough information to answer this question."
        )
        assert res["sources"] == []


@patch("app.services.embedding_service.OpenAI")
def test_embedding_service_success(mock_openai_class):
    """Tests successful embedding generation."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client

    mock_resp = MagicMock()
    mock_resp.data = [MagicMock(embedding=[0.1] * 1536)]
    mock_client.embeddings.create.return_value = mock_resp

    with patch("app.services.embedding_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.EMBEDDING_MODEL = "text-embedding-3-small"

        service = EmbeddingService()
        embeddings = service.get_embeddings(["test text"])
        assert len(embeddings) == 1
        assert len(embeddings[0]) == 1536


def test_embedding_service_missing_key():
    """Tests that missing API key raises ValueError."""
    with patch("app.services.embedding_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = None
        service = EmbeddingService()
        with pytest.raises(ValueError, match="OpenAI API key is not configured"):
            service.get_embeddings(["test text"])


def test_embedding_service_dummy_key():
    """Tests that dummy key raises ValueError."""
    with patch("app.services.embedding_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "dummy-key"
        service = EmbeddingService()
        with pytest.raises(ValueError, match="OpenAI API key is not configured"):
            service.get_embeddings(["test text"])


@patch("app.services.embedding_service.OpenAI")
def test_embedding_service_error(mock_openai_class):
    """Tests error handling when embedding creation fails."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client
    mock_client.embeddings.create.side_effect = Exception("OpenAI error")

    with patch("app.services.embedding_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.EMBEDDING_MODEL = "text-embedding-3-small"

        service = EmbeddingService()
        with pytest.raises(RuntimeError, match="OpenAI embedding generation failed"):
            service.get_embeddings(["test text"])


@patch("app.services.answer_service.OpenAI")
def test_answer_service_with_chunks(mock_openai_class):
    """Tests answer generation with multiple chunks."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="This is a detailed answer based on the provided context."
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    with patch("app.services.answer_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.OPENAI_MODEL = "gpt-4o-mini"

        ans_service = AnswerService()
        chunks = [
            {"text": "fact 1", "metadata": {"document": "d1.pdf", "page": 1}},
            {"text": "fact 2", "metadata": {"document": "d2.pdf", "page": 2}},
        ]
        res = ans_service.generate_answer("query", chunks)
        assert res["answer"] == "This is a detailed answer based on the provided context."
        assert len(res["sources"]) == 2


def test_answer_service_missing_key():
    """Tests that missing API key raises ValueError."""
    with patch("app.services.answer_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = None
        service = AnswerService()
        chunks = [{"text": "text", "metadata": {"document": "d.pdf", "page": 1}}]
        with pytest.raises(ValueError, match="OpenAI API key is not configured"):
            service.generate_answer("query", chunks)


def test_answer_service_dummy_key():
    """Tests that dummy key raises ValueError."""
    with patch("app.services.answer_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "dummy-key"
        service = AnswerService()
        chunks = [{"text": "text", "metadata": {"document": "d.pdf", "page": 1}}]
        with pytest.raises(ValueError, match="OpenAI API key is not configured"):
            service.generate_answer("query", chunks)


@patch("app.services.answer_service.OpenAI")
def test_answer_service_error(mock_openai_class):
    """Tests error handling when answer generation fails."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client
    mock_client.chat.completions.create.side_effect = Exception("OpenAI error")

    with patch("app.services.answer_service.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.OPENAI_MODEL = "gpt-4o-mini"

        service = AnswerService()
        chunks = [{"text": "text", "metadata": {"document": "d.pdf", "page": 1}}]
        with pytest.raises(RuntimeError, match="Failed to generate answer"):
            service.generate_answer("query", chunks)


@patch("app.services.query_rewriter.OpenAI")
def test_query_rewriter_error(mock_openai_class):
    """Tests error handling when query rewriting fails."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client
    mock_client.chat.completions.create.side_effect = Exception("OpenAI error")

    with patch("app.services.query_rewriter.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.OPENAI_MODEL = "gpt-4o-mini"

        rewriter = QueryRewriter()
        result = rewriter.rewrite("test question")
        assert result == "test question"


@patch("app.services.query_rewriter.OpenAI")
def test_query_rewriter_no_content(mock_openai_class):
    """Tests query rewriter when response has no content."""
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client

    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content=None))]
    mock_client.chat.completions.create.return_value = mock_resp

    with patch("app.services.query_rewriter.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        mock_settings.OPENAI_MODEL = "gpt-4o-mini"

        rewriter = QueryRewriter()
        result = rewriter.rewrite("test question")
        assert result == "test question"


def test_query_rewriter_missing_key():
    """Tests that missing API key raises ValueError."""
    with patch("app.services.query_rewriter.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = None
        rewriter = QueryRewriter()
        with pytest.raises(ValueError, match="OpenAI API key is not configured"):
            rewriter.rewrite("test")


def test_query_rewriter_dummy_key():
    """Tests that dummy key raises ValueError."""
    with patch("app.services.query_rewriter.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "dummy-key"
        rewriter = QueryRewriter()
        with pytest.raises(ValueError, match="OpenAI API key is not configured"):
            rewriter.rewrite("test")
