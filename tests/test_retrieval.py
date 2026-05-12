from unittest.mock import MagicMock, patch

import pytest

from app.services.retrieval_service import RetrievalService
from app.services.vector_store_service import VectorStoreService


@patch("app.services.vector_store_service.db_manager.get_collection")
def test_vector_store_store_chunks(mock_get_col):
    """Tests chunk serialization and insertion into ChromaDB."""
    mock_collection = MagicMock()
    mock_get_col.return_value = mock_collection

    store_service = VectorStoreService()
    chunks = [
        {"text": "chunk1", "metadata": {"document": "test.pdf", "page": 1}},
        {"text": "chunk2", "metadata": {"document": "test.pdf", "page": 2}},
    ]
    embeddings = [[0.1] * 1536, [0.2] * 1536]

    store_service.store_chunks("doc-123", chunks, embeddings)
    mock_collection.add.assert_called_once()


@patch("app.services.retrieval_service.db_manager.get_collection")
def test_retrieval_service_query(mock_get_col):
    """Tests formatting of results returned by RetrievalService."""
    mock_collection = MagicMock()
    mock_get_col.return_value = mock_collection

    mock_collection.query.return_value = {
        "documents": [["chunk1", "chunk2"]],
        "metadatas": [
            [
                {"document": "test.pdf", "page": 1},
                {"document": "test.pdf", "page": 2},
            ]
        ],
    }

    retrieval_service = RetrievalService()
    results = retrieval_service.retrieve_relevant_chunks([0.1] * 1536, n_results=2)

    assert len(results) == 2
    assert results[0]["text"] == "chunk1"
    assert results[0]["metadata"]["page"] == 1


@patch("app.services.vector_store_service.db_manager.get_collection")
def test_vector_store_error(mock_get_col):
    """Tests error handling when storing chunks fails."""
    mock_collection = MagicMock()
    mock_get_col.return_value = mock_collection
    mock_collection.add.side_effect = Exception("Database error")

    store_service = VectorStoreService()
    chunks = [{"text": "chunk1", "metadata": {"document": "test.pdf", "page": 1}}]
    embeddings = [[0.1] * 1536]

    with pytest.raises(RuntimeError, match="Database insertion failed"):
        store_service.store_chunks("doc-123", chunks, embeddings)


@patch("app.services.retrieval_service.db_manager.get_collection")
def test_retrieval_service_error(mock_get_col):
    """Tests error handling when query fails."""
    mock_collection = MagicMock()
    mock_get_col.return_value = mock_collection
    mock_collection.query.side_effect = Exception("Database error")

    retrieval_service = RetrievalService()

    with pytest.raises(RuntimeError, match="Database query failed"):
        retrieval_service.retrieve_relevant_chunks([0.1] * 1536)


@patch("app.services.retrieval_service.db_manager.get_collection")
def test_retrieval_service_empty_results(mock_get_col):
    """Tests retrieval when no results are found."""
    mock_collection = MagicMock()
    mock_get_col.return_value = mock_collection
    mock_collection.query.return_value = {"documents": [[]]}

    retrieval_service = RetrievalService()
    results = retrieval_service.retrieve_relevant_chunks([0.1] * 1536)

    assert results == []


@patch("app.services.retrieval_service.db_manager.get_collection")
def test_retrieval_service_mismatched_metadata(mock_get_col):
    """Tests retrieval when metadata count differs from document count."""
    mock_collection = MagicMock()
    mock_get_col.return_value = mock_collection

    mock_collection.query.return_value = {
        "documents": [["chunk1", "chunk2"]],
        "metadatas": [
            [{"document": "test.pdf", "page": 1}]
        ],
    }

    retrieval_service = RetrievalService()
    results = retrieval_service.retrieve_relevant_chunks([0.1] * 1536)

    assert len(results) == 2
    assert results[0]["metadata"]["document"] == "test.pdf"
    assert results[1]["metadata"] == {}
