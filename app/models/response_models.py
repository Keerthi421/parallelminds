from pydantic import BaseModel


class UploadResponse(BaseModel):
    """Response schema for document upload."""

    message: str
    document_id: str


class SourceMetadata(BaseModel):
    """Source reference for context citations."""

    document: str
    page: int


class AskResponse(BaseModel):
    """Response schema for question answering."""

    answer: str
    sources: list[SourceMetadata]


class HealthResponse(BaseModel):
    """Response schema for health monitoring."""

    status: str
