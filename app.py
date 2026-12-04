from typing import Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from retrieval import run_llm, clear_history

app = FastAPI(title="Daniel's Resume AI API")


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    thread_id: str


class ClearChatRequest(BaseModel):
    thread_id: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    grounded: Optional[bool]
    retries: int


def format_sources(context_docs):
    sources = []

    for doc in context_docs or []:
        if isinstance(doc, dict):
            metadata = doc.get("metadata", {}) or {}
        else:
            metadata = getattr(doc, "metadata", {}) or {}

        source = str(metadata.get("source", "Unknown"))

        if source not in sources:
            sources.append(source)

    return sources


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        if not request.message.strip():
            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty."
            )

        result = run_llm(
            query=request.message,
            thread_id=request.thread_id
        )

        return ChatResponse(
            answer=result.get("answer", ""),
            sources=format_sources(
                result.get("context", [])
            ),
            grounded=result.get("grounded"),
            retries=result.get("retries", 0)
        )

    except HTTPException:
        raise

    except Exception as e:
        print("CHAT API ERROR:", repr(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to generate AI response."
        )


@app.post("/clear-chat")
def clear_chat(request: ClearChatRequest):
    try:
        clear_history(request.thread_id)

        return {
            "success": True,
            "message": "Conversation cleared."
        }

    except Exception as e:
        print("CLEAR CHAT ERROR:", repr(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to clear conversation."
        )


@app.get("/health")
def health():
    return {
        "status": "online",
        "service": "Resume AI API"
    }
