from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api import ask, health, upload
from app.core.logger import logger

app = FastAPI(
    title="Parallel Minds",
    description=(
        "Personal Knowledge Assistant API for Retrieval-Augmented Generation. "
        "Allows uploading PDFs and querying them with citation-backed answers."
    ),
    version="1.0.0",
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catches and handles unhandled application exceptions globally."""
    logger.error(f"Global error on path {request.url.path}: {exc!s}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected server error occurred."},
    )


# Register routers
app.include_router(health.router, tags=["Health"])
app.include_router(upload.router, tags=["Documents"])
app.include_router(ask.router, tags=["QA & Search"])
