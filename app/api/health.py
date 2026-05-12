from fastapi import APIRouter

from app.models.response_models import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Returns the application health status."""
    return HealthResponse(status="healthy")
