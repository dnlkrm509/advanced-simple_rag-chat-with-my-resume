from pathlib import Path
from langgraph.graph import StateGraph, START, END
from presentation.state import PresentationState
from presentation.nodes.nodes import (
    plan_slides,
    generate_pptx,
    validate_pptx
)


builder = StateGraph(PresentationState)

builder.add_node("plan_slides", plan_slides)
builder.add_node("generate_pptx", generate_pptx)
builder.add_node("validate_pptx", validate_pptx)

builder.add_edge(START, "plan_slides")
builder.add_edge("plan_slides", "generate_pptx")
builder.add_edge("generate_pptx", "validate_pptx")
builder.add_edge("validate_pptx", END)

presentation_graph = builder.compile()

BASE_DIR = Path(__file__).resolve().parent.parent

PRESENTATION_GRAPH_PATH = (
    BASE_DIR / "presentation_graph.png"
)

PRESENTATION_GRAPH_PATH.write_bytes(
    presentation_graph.get_graph().draw_mermaid_png()
)

print(
    f"Presentation graph saved to: "
    f"{PRESENTATION_GRAPH_PATH}"
)