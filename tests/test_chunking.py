from app.services.chunk_service import ChunkService


def test_chunk_service():
    """Tests that ChunkService splits pages of text and preserves metadata."""
    service = ChunkService()
    pages_text = [
        (1, "This is page one content. " * 50),
        (2, "This is page two content. " * 50),
    ]

    chunks = service.create_chunks(pages_text, "test_document.pdf")

    assert len(chunks) > 0
    first_chunk = chunks[0]
    assert "text" in first_chunk
    assert first_chunk["metadata"]["document"] == "test_document.pdf"
    assert first_chunk["metadata"]["page"] in [1, 2]
