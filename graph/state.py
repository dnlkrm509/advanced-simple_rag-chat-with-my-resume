from typing import TypedDict


class RAGState(TypedDict):
    question: str
    documents: str
    generation: str
    feedback: str

    hallucination_passed: bool
    relevance_passed: bool
    validation_passed: bool

    retries: int
    max_retries: int
