from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Schema for query questions sent to the system."""

    question: str = Field(
        ...,
        min_length=1,
        description="The question to ask about the uploaded documents.",
    )
