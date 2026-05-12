from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@patch("app.api.ask.query_rewriter.rewrite")
@patch("app.api.ask.embedding_service.get_embeddings")
@patch("app.api.ask.retrieval_service.retrieve_relevant_chunks")
@patch("app.api.ask.answer_service.generate_answer")
def test_ask_question_flow(mock_gen, mock_retrieve, mock_embed, mock_rewrite):
    """Tests the complete /ask orchestration flow with mocks."""
    mock_rewrite.return_value = "optimized question"
    mock_embed.return_value = [[0.1] * 1536]
    mock_retrieve.return_value = [
        {"text": "grounding text", "metadata": {"document": "doc.pdf", "page": 3}}
    ]
    mock_gen.return_value = {
        "answer": "Grounding answer from doc.",
        "sources": [{"document": "doc.pdf", "page": 3}],
    }

    with patch("app.api.ask.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/ask", json={"question": "What is this?"})

    assert response.status_code == 200
    json_data = response.json()
    assert json_data["answer"] == "Grounding answer from doc."
    assert len(json_data["sources"]) == 1
    assert json_data["sources"][0]["document"] == "doc.pdf"
    assert json_data["sources"][0]["page"] == 3


def test_ask_empty_question():
    """Tests that empty questions trigger validation errors."""
    with patch("app.api.ask.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_whitespace_only_question():
    """Tests that whitespace-only questions are rejected."""
    with patch("app.api.ask.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400
    assert "Question cannot be empty" in response.json()["detail"]


def test_ask_missing_api_key():
    """Tests that missing OpenAI API key raises 500 error."""
    with patch("app.api.ask.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = None
        response = client.post("/ask", json={"question": "What is this?"})
    assert response.status_code == 500
    assert "OpenAI API key is missing" in response.json()["detail"]


@patch("app.api.ask.embedding_service.get_embeddings")
def test_ask_embedding_fails(mock_embed):
    """Tests error handling when embedding generation fails."""
    mock_embed.return_value = []

    with patch("app.api.ask.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        with patch("app.api.ask.query_rewriter.rewrite") as mock_rewrite:
            mock_rewrite.return_value = "optimized question"
            response = client.post("/ask", json={"question": "What is this?"})

    assert response.status_code == 400
    assert "Could not generate query embedding" in response.json()["detail"]


@patch("app.api.ask.query_rewriter.rewrite")
def test_ask_generic_error(mock_rewrite):
    """Tests generic exception handling in ask endpoint."""
    mock_rewrite.side_effect = Exception("Unexpected error")

    with patch("app.api.ask.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/ask", json={"question": "What is this?"})

    assert response.status_code == 500
    assert "An error occurred while processing your question" in response.json()["detail"]
