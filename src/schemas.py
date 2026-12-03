"""Request and response formats for the API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

# A featured paper such as nested_learning, or a runtime-built one such as arxiv-2305-18290.
PaperId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_\-]{1,63}$")]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=500)]


class QuestionRequest(BaseModel):
    anchor_id: PaperId = Field(description="Which paper's corpus to search, from GET /papers.")
    question: Question = Field(description="The question to answer.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "anchor_id": "nested_learning",
                "question": "How have later papers used test-time memorization?",
            }
        }
    }


class Source(BaseModel):
    title: str
    authors: str | None = None
    year: int | None = None


class PredictResponse(BaseModel):
    anchor_id: str
    answer: str
    sources: list[Source]
    model: str
    setup: str
    latency_ms: int


class Passage(BaseModel):
    rank: int
    text: str
    paper_id: str
    title: str
    authors: str | None = None
    year: int | None = None
    score: float | None = None


class ExplainResponse(BaseModel):
    anchor_id: str
    question: str
    passages: list[Passage]
    setup: str


ArxivInput = Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=200)]


class BuildRequest(BaseModel):
    paper: ArxivInput = Field(
        description="An arXiv link or ID, such as 2305.18290. Find titles with /papers/search."
    )

    model_config = {"json_schema_extra": {"example": {"paper": "https://arxiv.org/abs/2305.18290"}}}


class PaperSummary(BaseModel):
    id: str
    featured: bool
    arxiv: str | None = None
    title: str
    authors: str | None = None
    year: int | None = None
    citing_papers: int
    quality: float | None = None
    built_at: str | None = None


class SearchResult(BaseModel):
    arxiv: str
    title: str
    authors: str | None = None
    year: int | None = None
    citation_count: int = 0
    paper_id: str | None = Field(None, description="Set when the paper is already served.")


class VerifyRequest(QuestionRequest):
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]


class ClaimCheck(BaseModel):
    claim: str
    verdict: str = Field(description="SUPPORTED, PARTIAL or NOT_SUPPORTED")
    source: int | None = Field(None, description="The supporting passage's rank in /explain")
    paper_id: str | None = None
    title: str | None = None
    quote: str | None = None


class VerifyResponse(BaseModel):
    anchor_id: str
    faithfulness: float | None
    claims: list[ClaimCheck]
    judge: str
