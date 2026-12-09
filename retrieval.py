import time
from datetime import datetime
import traceback
from typing import Any, Dict
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()

from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from graph.utils import extract_text
from graph.graph import validation_graph
from presentation.graph import presentation_graph

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

AGENT_GRAPH_PATH = BASE_DIR / "agent_graph.png"
VALIDATION_GRAPH_PATH = BASE_DIR / "validation_graph.png"
PRESENTATION_GRAPH_PATH = BASE_DIR / "presentation_graph.png"

RELEVANT_NUM = 3
MAX_RETRIES = 1

# MODEL = "qwen3:8b" # ollama
MODEL = "openai/gpt-oss-120b" # groq
# MODEL = "gpt-6.2-sol" # openai
# MODEL = "models/gemini-4-hydrogen"  # google_genai

PERSIST_DIRECTORY = "./.chroma"
COLLECTION_NAME = "rag-chroma"

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIRECTORY,
)

llm = init_chat_model(model=MODEL, model_provider="groq", max_tokens=1024)


@tool(response_format="content_and_artifact")
def context_retrieval(query: str):
    """Retrieve relevant documents and serialize them before passing to the agent."""
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RELEVANT_NUM,
            "fetch_k": 15,
            "lambda_mult": 0.7
        }
    )

    docs = retriever.invoke(query)

    compressed_docs = "\n".join(
        f"""
        Source: {doc.metadata.get('source', 'Unknown')}
        
        Documents:
        {doc.page_content}
        """
        for doc in docs
    )

    return compressed_docs, docs


system_prompt = """
You are a helpful AI assistant specialising in Daniel's resume
and GitHub repositories.

You have access to a tool called context_retrieval.

Instructions:

1. For every question related to Daniel's resume and GitHub
   repositories, you MUST call context_retrieval.

2. Use retrieved documents as your primary source of information.

3. Cite retrieved document sources in your answers.

4. Never invent document sources or information.

5. If retrieved documents do not contain the answer,
   explicitly say that you don't have enough information.

6. For general conversational questions, respond naturally
   without calling the retrieval tool.

7. Never use external information to answer questions
   about Daniel's resume.

8. When asked to regenerate an answer, follow the latest
   correction instructions and use the available retrieved
   documents as evidence.
   
9. When the user requests a PowerPoint, presentation, or slides,
   provide the information needed for the presentation.
   Do not substitute a plain-text outline for the requested file.
   The application handles actual PowerPoint generation separately.
"""

agent_checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[context_retrieval],
    system_prompt=system_prompt,
    checkpointer=agent_checkpointer,
)

# Agent graph
agent_graph = agent.get_graph()

(BASE_DIR / "agent_graph.png").write_bytes(
    agent_graph.draw_mermaid_png()
)


# Validation graph
validation_png = validation_graph.get_graph().draw_mermaid_png()

(BASE_DIR / "validation_graph.png").write_bytes(
    validation_png
)
print(f"Graph saved to: {AGENT_GRAPH_PATH}, {VALIDATION_GRAPH_PATH}")

def clear_history(thread_id: str):
    """Clear conversation history for a thread."""

    agent_checkpointer.delete_thread(thread_id)


def get_doc_metadata(doc):
    """Support both LangChain Documents and serialized dictionaries."""

    if isinstance(doc, dict):
        return doc.get("metadata", {}) or {}

    return getattr(doc, "metadata", {}) or {}


def get_doc_content(doc):
    """Extract document content from either representation."""

    if isinstance(doc, dict):
        return doc.get("page_content", doc.get("content", ""))

    return getattr(doc, "page_content", "")


def format_documents(documents):
    formatted = []
    for doc in documents:
        metadata = get_doc_metadata(doc)
        content = get_doc_content(doc)

        formatted.append(
            f"""
            Source: {metadata.get('source', 'Unknown')}

            Content:
            {content}
            """
        )

    return "\n\n".join(formatted)



def get_final_answer(messages):
    final_message = next(
        (
            message for message in reversed(messages)
            if isinstance(message, AIMessage)
            and not message.tool_calls
        ),
        None
    )

    if final_message is None:
        return "I couldn't generate an answer."

    return extract_text(final_message)


def get_retrieved_documents(messages):
    documents = []
    for message in messages:
        if (
            isinstance(message, ToolMessage)
            and message.name == "context_retrieval"
            and hasattr(message, "artifact")
            and isinstance(message.artifact, list)
        ):
            documents.extend(message.artifact)

    return documents


def run_llm(
        query: str,
        thread_id: str,
        progress_callback=None,
        presentation_requested: bool = False,
        presentation_request: str = ""
) -> Dict[str, Any]:
    pipeline_start = time.perf_counter()

    timings = {}

    def update_progress(message: str):
        if progress_callback:
            progress_callback(message)
        else:
            print(message)

    def record_time(stage: str, start: float):
        elapsed = time.perf_counter() - start
        timings[stage] = elapsed

        update_progress(
            f"{stage}: {elapsed:.2f} seconds"
        )

        return elapsed

    update_progress("\n-- START RAG PIPELINE --")

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }
    current = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # GET PREVIOUS CONVERSATION LENGTH
    previous_state = agent.get_state(config)

    previous_count = len(
        previous_state.values.get("messages", [])
    )

    update_progress("-- RUN AGENT --")
    agent_start = time.perf_counter()

    retrieval_start = None
    retrieval_elapsed = 0
    response = None

    for chunk in agent.stream(
            {
                "messages": [
                    HumanMessage(
                        content=f"""
                    Current date: {current}

                    User question:
                    {query}
                    """
                    )
                ]
            },
            config=config,
            stream_mode="updates"
    ):
        for node, update in chunk.items():
            if node == "model":
                update_progress("AI agent is processing the question...")

                messages = update.get("messages", [])

                for message in messages:
                    if getattr(message, "tool_calls", None):
                        retrieval_start = time.perf_counter()
                        update_progress("Searching relevant resume and GitHub documents...")

            elif node == "tools":
                if retrieval_start is not None:
                    retrieval_elapsed += (
                            time.perf_counter() - retrieval_start
                    )
                    retrieval_start = None
                update_progress("Documents successfully retrieved.")



    record_time("Agent execution", agent_start)
    response = agent.get_state(config).values
    timings["Document retrieval"] = retrieval_elapsed

    # Only previous conversation, excluding current turn
    chat_history = [
        message
        for message in previous_state.values.get("messages", [])
        if isinstance(message, HumanMessage)
           or (
                   isinstance(message, AIMessage)
                   and not message.tool_calls
           )
    ]
    # Only inspect messages belonging to the current turn.
    current_messages = response["messages"][previous_count:]

    answer = get_final_answer(response["messages"])

    documents = get_retrieved_documents(current_messages)

    def update_agent_answer(config, answer):
        latest_state = agent.get_state(config)
        messages = latest_state.values.get("messages", [])

        for message in reversed(messages):
            if isinstance(message, AIMessage) and not message.tool_calls:
                corrected_message = AIMessage(
                    content=answer,
                    id=message.id
                )

                agent.update_state(
                    config,
                    {"messages": [corrected_message]}
                )

                return


    # CHECK RETRIEVAL
    was_retrieval_used = any(
        isinstance(message, ToolMessage)
        and message.name == "context_retrieval"
        for message in current_messages
    )

    if not was_retrieval_used:
        update_progress("-- GENERAL CONVERSATION: SKIP GRADERS --")

        return {
            "answer": answer,
            "context": [],
            "grounded": None,
            "retries": 0
        }

    if not documents:
        update_progress("-- NO DOCUMENTS RETRIEVED --")

        answer = (
            "I couldn't find relevant information "
            "in Daniel's resume or GitHub documents."
        )

        update_agent_answer(config, answer)

        return {
            "answer": answer,
            "context": [],
            "grounded": False,
            "retries": 0
        }

    formatted_documents = format_documents(documents)


    # VALIDATION GRAPH
    update_progress("-- START VALIDATION GRAPH --")

    validation_start = time.perf_counter()

    initial_state = {
        "question": query,
        "chat_history": chat_history,
        "documents": formatted_documents,
        "generation": answer,
        "feedback": "",
        "hallucination_passed": False,
        "relevance_passed": False,
        "validation_passed": False,
        "retries": 0,
        "max_retries": MAX_RETRIES
    }

    result = validation_graph.invoke(initial_state)

    record_time(
        "Validation graph execution",
        validation_start
    )

    # Extract final state
    answer = result["generation"]

    grounded = result["validation_passed"]
    retries = result["retries"]


    presentation_path = None
    presentation_error = None

    if grounded:
        update_progress("-- VALIDATION SUCCESS --")

        update_progress(
            f"Presentation requested: {presentation_requested}"
        )

        if presentation_requested:
            update_progress(
                "-- START PRESENTATION GENERATION GRAPH --"
            )

            presentation_start = time.perf_counter()

            presentation_state = {
                "question": query,
                "final_answer": answer,
                "documents": formatted_documents,
                "chat_history": chat_history,
                "presentation_request": presentation_request or query,
                "slide_count": 8,
                "slide_plan": [],
                "deck_title": "",
                "deck_subtitle": "",
                "output_path": "",
                "presentation_valid": False,
                "error": ""
            }

            try:
                presentation_result = presentation_graph.invoke(
                    presentation_state
                )

                if presentation_result.get("presentation_valid"):
                    presentation_path = presentation_result.get(
                        "output_path"
                    )

                    update_progress(
                        "-- PRESENTATION GENERATED SUCCESSFULLY --"
                    )
                else:
                    presentation_error = presentation_result.get(
                        "error",
                        "Presentation validation failed."
                    )

            except Exception as exc:
                presentation_error = (
                    f"{type(exc).__name__}: {exc}\n"
                    f"{traceback.format_exc()}"
                )

                update_progress(
                    f"-- PRESENTATION GENERATION FAILED: "
                    f"{presentation_error} --"
                )

            finally:
                timings["Presentation generation"] = (
                    time.perf_counter() - presentation_start
                )

    else:
        update_progress("-- VALIDATION FAILED --")
        answer = (
            "I couldn't generate a sufficiently reliable answer "
            "based on the available resume documents."
        )


    update_agent_answer(config, answer)

    total_time = time.perf_counter() - pipeline_start

    return {
        "answer": answer,
        "context": documents,
        "grounded": grounded,
        "retries": retries,
        "timings": timings,
        "total_time": total_time,
        "presentation_path": presentation_path,
        "presentation_error": presentation_error
    }




if __name__ == "__main__":
    result = run_llm(
        query="What AI project has been carried out?",
        thread_id="user123"
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nGROUNDED:")
    print(result["grounded"])

    print("\nRETRIES:")
    print(result["retries"])

    print("\nSOURCES:")

    for doc in result["context"]:

        metadata = get_doc_metadata(doc)
        content = get_doc_content(doc)

        print("\nSource:", metadata.get("source", "Unknown"))
        print("\nContent:", content)