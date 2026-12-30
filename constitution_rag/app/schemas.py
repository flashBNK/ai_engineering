from pydantic import BaseModel, ConfigDict


class Citation(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    ref: str
    article: str | None = None
    part: int | None = None
    quote: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[Citation]
    took_ms: float
    collection_version: str
