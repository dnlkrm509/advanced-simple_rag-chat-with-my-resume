from typing import TypedDict, List, Dict, Any, Optional


class PresentationState(TypedDict, total=False):
    # Original user request
    question: str

    # Information supplied by the RAG pipeline
    final_answer: str
    documents: str
    chat_history: List[Any]

    # Presentation configuration
    presentation_request: str
    slide_count: int

    # Generated content
    slide_plan: List[Dict[str, Any]]

    # Output
    output_path: Optional[str]
    presentation_valid: bool
    error: Optional[str]

    deck_title: str
    deck_subtitle: str
