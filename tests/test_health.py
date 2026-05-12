from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    """Tests the health monitoring endpoint returns 200 and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
