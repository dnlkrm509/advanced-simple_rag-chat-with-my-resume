
from langgraph.graph import StateGraph, START, END

from graph.nodes.nodes import (
    grade_hallucination,
    grade_relevance,
    retry_check,
    regenerate,
    route_hallucination,
    route_relevance,
    route_retry
)

from graph.state import RAGState


builder = StateGraph(RAGState)

# Nodes
builder.add_node("hallucination", grade_hallucination)
builder.add_node("relevance", grade_relevance)
builder.add_node("retry_check", retry_check)
builder.add_node("regenerate", regenerate)

# Entry point
builder.add_edge(START, "hallucination")

# Hallucination routing
builder.add_conditional_edges(
    "hallucination",
    route_hallucination,
    {
        "relevance": "relevance",
        "retry_check": "retry_check"
    }
)

# Relevance routing
builder.add_conditional_edges(
    "relevance",
    route_relevance,
    {
        "success": END,
        "retry_check": "retry_check"
    }
)

# Retry decision
builder.add_conditional_edges(
    "retry_check",
    route_retry,
    {
        "regenerate": "regenerate",
        "failure": END
    }
)

# Regeneration loops back to validation
builder.add_edge("regenerate", "hallucination")

# Compile
validation_graph = builder.compile()