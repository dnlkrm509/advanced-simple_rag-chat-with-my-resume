import time
from datetime import datetime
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
from graders import answer_grader, hallucination_grader
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
GRAPH_PATH = BASE_DIR / "graph.png"

RELEVANT_NUM = 2
MAX_RETRIES = 1

# MODEL = "qwen3:8b" # ollama
MODEL = "openai/gpt-oss-120b" # groq
# MODEL = "gpt-6.2-sol" # openai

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
        search_kwargs={"k": RELEVANT_NUM}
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
"""

checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[context_retrieval],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
)

graph = agent.get_graph()
png_data = graph.draw_mermaid_png()
GRAPH_PATH.write_bytes(png_data)
print(f"Graph saved to: {GRAPH_PATH}")

def clear_history(thread_id: str):
    """Clear conversation history for a thread."""

    checkpointer.delete_thread(thread_id)


def extract_text(message: AIMessage) -> str:
    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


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


def invoke_agent(
    messages,
    config,
):
    return agent.invoke(
        {"messages": messages},
        config=config
    )



def run_llm(query: str, thread_id: str, progress_callback=None) -> Dict[str, Any]:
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


    # Only inspect messages belonging to the current turn.
    current_messages = response["messages"][previous_count:]

    answer = get_final_answer(response["messages"])

    documents = get_retrieved_documents(current_messages)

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

        return {
            "answer": (
                "I couldn't find relevant information "
                "in Daniel's resume or GitHub documents."
            ),
            "context": [],
            "grounded": False,
            "retries": 0
        }

    formatted_documents = format_documents(documents)

    # VALIDATION LOOP
    for attempt in range(MAX_RETRIES + 1):
        update_progress(f"\n-- VALIDATION ATTEMPT {attempt + 1} --")

        update_progress("-- CHECK HALLUCINATIONS --")

        hallucination_start = time.perf_counter()

        hallucination_score = hallucination_grader.invoke(
            {
                "documents": formatted_documents,
                "generation": answer
            }
        )

        record_time(
            "Hallucination grading",
            hallucination_start
        )

        update_progress(
            f"-- HALLUCINATION SCORE: {hallucination_score.binary_score} --"
        )

        if not hallucination_score.binary_score:
            feedback = """
            Your previous answer was not fully supported
            by the retrieved documents.

            Correct the answer using ONLY the retrieved
            evidence. Remove unsupported claims.
            """

        else:
            update_progress("-- CHECK ANSWER RELEVANCE --")

            relevance_start = time.perf_counter()

            answer_score = answer_grader.invoke(
                {
                    "question": query,
                    "generation": answer
                }
            )

            record_time(
                "Answer relevance grading",
                relevance_start
            )

            update_progress(
                f"-- ANSWER SCORE: {answer_score.binary_score} --"
            )

            if answer_score.binary_score:
                update_progress("-- VALIDATION SUCCESS --")

                total_time = time.perf_counter() - pipeline_start

                return {
                    "answer": answer,
                    "context": documents,
                    "grounded": True,
                    "retries": attempt,
                    "timings": timings,
                    "total_time": total_time
                }

            feedback = """
            Your previous answer did not adequately
            address the user's question.

            Provide a complete and direct answer using
            the retrieved evidence. Do not invent facts.
            """

        # CONDITIONAL REGENERATION
        if attempt < MAX_RETRIES:
            update_progress("-- VALIDATION FAILED. REGENERATING ANSWER... --")

            regeneration_start = time.perf_counter()
            response = agent.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content=f"""
                            Original question:
                            {query}

                            Validation feedback:
                            {feedback}

                            Retrieved documents:
                            {formatted_documents}

                            Generate a corrected answer.
                            """
                        )
                    ]
                },
                config=config
            )

            record_time(
                "Answer regeneration",
                regeneration_start
            )
            answer = get_final_answer(response["messages"])

    update_progress("-- MAXIMUM RETRIES REACHED --")

    return {
        "answer": (
            "I couldn't generate a sufficiently reliable answer "
            "based on the available resume documents."
        ),
        "context": documents,
        "grounded": False,
        "retries": MAX_RETRIES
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