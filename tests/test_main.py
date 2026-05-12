from unittest.mock import patch

from fastapi import HTTPException, status
from fastapi.testclient import TestClient

from app.main import app, global_exception_handler

client = TestClient(app)


def test_global_exception_handler():
    """Tests that global exception handler is registered."""
    assert app.exception_handlers.get(Exception) is not None


def test_global_exception_handler_logging():
    """Tests that global exception handler logs errors."""
    from unittest.mock import AsyncMock, MagicMock

    with patch("app.main.logger") as mock_logger:
        request = MagicMock()
        request.url.path = "/test"
        exc = Exception("Test error")

        import asyncio

        asyncio.run(global_exception_handler(request, exc))
        mock_logger.error.assert_called_once()


def test_health_check():
    """Tests health check endpoint returns 200."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
