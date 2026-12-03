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




RELEVANT_NUM = 3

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
You are an helpful AI assistant specialising in GitHub repositories.

You have access to a tool called context_retrieval.

Instructions:

1. For EVERY question related to Daniel's resume 
    and Daniel's GitHub repositories you MUST 
    call context_retrieval before answering.
    
2. Use the retrieved documents as the primary 
    source of information.

3. Always cite the retrieved document sources provide by 
    retrieval tool.

4. Never invent document sources.

5. For general conversational questions, respond naturally 
    without calling the retrieval tool.

6. If the retrieved documents does not contain 
    the answer, explicitly say so.
"""

checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[context_retrieval],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
)

def clear_history(thread_id: str):
    """Clear conversation history for a thread."""
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }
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


def run_llm(query: str, thread_id: str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer the query using retrieved documents.

    Args:
        query (str): The user's query to run
        thread_id (str): The thread to run

    Returns:
        Dictionary:
            - answer: The generated answer.
            - context: List of retrieved documents.
    """

    current = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    messages = [
        HumanMessage(
            content=f"Current date: {current}",
        ),
        HumanMessage(content=query)
    ]

    response = agent.invoke(
        {"messages": messages},
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        }
    )

    final_message = next(
        (
            message
            for message in reversed(response["messages"])
            if isinstance(message, AIMessage)
               and not message.tool_calls
        ),
        None
    )

    answer = extract_text(final_message)

    context = []
    for message in response["messages"]:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            if isinstance(message.artifact, list):
                context.extend(message.artifact)

    return {"answer": answer, "context": context}



if __name__ == "__main__":
    result = run_llm(
        query="What AI project has been carried out?",
        thread_id="user123"
    )
    print(result["answer"])
    for doc in result["context"]:
        print("\nSource:", doc.metadata.get("source", "Unknown"))
        print("\nContent:", doc.page_content)