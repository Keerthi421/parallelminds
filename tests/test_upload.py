from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@patch("app.api.upload.pdf_service.extract_text")
@patch("app.api.upload.embedding_service.get_embeddings")
@patch("app.api.upload.vector_store_service.store_chunks")
def test_upload_pdf(mock_store, mock_embed, mock_extract):
    """Tests upload logic for a valid PDF, mocking services."""
    mock_extract.return_value = [(1, "extracted page text")]
    mock_embed.return_value = [[0.1] * 1536]

    file_content = b"%PDF-1.4 mock pdf content"
    files = {"file": ("test.pdf", file_content, "application/pdf")}

    with patch("app.api.upload.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/upload", files=files)

    assert response.status_code == 200
    json_data = response.json()
    assert json_data["message"] == "Document uploaded successfully"
    assert "document_id" in json_data


def test_upload_invalid_file_type():
    """Tests that non-PDF files are rejected with 400 status."""
    files = {"file": ("test.txt", b"plain text", "text/plain")}
    with patch("app.api.upload.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/upload", files=files)

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_upload_missing_api_key():
    """Tests that missing OpenAI API key raises 500 error."""
    files = {"file": ("test.pdf", b"%PDF-1.4", "application/pdf")}
    with patch("app.api.upload.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = None
        response = client.post("/upload", files=files)
    assert response.status_code == 500
    assert "OpenAI API key is missing" in response.json()["detail"]


@patch("app.api.upload.pdf_service.extract_text")
def test_upload_pdf_validation_error(mock_extract):
    """Tests that ValueError from pdf_service is caught and returned as 400."""
    mock_extract.side_effect = ValueError("Invalid PDF content")

    file_content = b"%PDF-1.4 mock pdf content"
    files = {"file": ("test.pdf", file_content, "application/pdf")}

    with patch("app.api.upload.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/upload", files=files)

    assert response.status_code == 400
    assert "Invalid PDF content" in response.json()["detail"]


@patch("app.api.upload.pdf_service.extract_text")
@patch("app.api.upload.chunk_service.create_chunks")
def test_upload_generic_error(mock_chunks, mock_extract):
    """Tests generic exception handling in upload endpoint."""
    mock_extract.return_value = [(1, "text")]
    mock_chunks.side_effect = Exception("Unexpected error")

    file_content = b"%PDF-1.4 mock pdf content"
    files = {"file": ("test.pdf", file_content, "application/pdf")}

    with patch("app.api.upload.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/upload", files=files)

    assert response.status_code == 500
    assert "An error occurred while processing the document" in response.json()["detail"]


def test_upload_no_filename():
    """Tests that upload without filename is rejected."""
    files = {"file": (None, b"%PDF-1.4", "application/pdf")}
    with patch("app.api.upload.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "mock-key"
        response = client.post("/upload", files=files)
    assert response.status_code == 422
