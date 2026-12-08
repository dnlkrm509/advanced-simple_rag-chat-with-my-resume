from typing import TypedDict
from langchain_core.messages import BaseMessage


class RAGState(TypedDict):
    question: str
    chat_history: list[BaseMessage]

    documents: str
    generation: str
    feedback: str

    hallucination_passed: bool
    relevance_passed: bool
    validation_passed: bool

    retries: int
    max_retries: int
