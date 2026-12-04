from typing import List, Dict, Any
import streamlit as st
import uuid

from retrieval import run_llm, clear_history



def _format_sources(context_docs: List[Any]) -> List[str]:
    sources = []
    for doc in context_docs:
        if isinstance(doc, dict):
            metadata = doc.get("metadata", {}) or {}
        else:
            metadata = getattr(doc, "metadata", {}) or {}

        source = str(metadata.get("source", "Unknown"))

        if source not in sources:
            sources.append(source)

    return sources



st.set_page_config(page_title="Chat With Resume", layout="centered")
st.title("Chat With Resume")
st.caption("Ask questions about Daniel's resume and GitHub projects.")


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


if "chats" not in st.session_state:
    st.session_state.chats = [
        {
            "role": "assistant",
            "content": (
                "Ask me anything about Daniel's resume. "
                "I'll retrieve relevant context and cite sources."
            ),
            "sources": [],
            "grounded": None,
            "retries": 0
        }
    ]


with st.sidebar:
    st.subheader("Conversation")
    if st.button("Clear Chat", use_container_width=True):

        clear_history(st.session_state.thread_id)
        st.session_state.pop("chats", None)
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chats = [
            {
                "role": "assistant",
                "content": (
                    "Chat cleared. Ask me anything about Daniel's resume."
                ),
                "sources": [],
                "grounded": None,
                "retries": 0
            }
        ]
        st.rerun()


for chat in st.session_state.chats:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])
        if chat.get("sources"):
            with st.expander("Sources"):
                for source in chat["sources"]:
                    st.markdown(f"- {source}")


        if chat["role"] == "assistant":
            if chat.get("grounded") is True:
                st.caption(
                    f"Grounded answer | Retries: {chat.get('retries', 0)}"
                )

            elif chat.get("grounded") is False:
                st.caption(
                    "Validation unsuccessful"
                )


prompt = st.chat_input("Ask a question about Daniel's resume...")
if prompt:
    st.session_state.chats.append(
        {
            "role": "user",
            "content": prompt,
            "sources": []
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response.
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving documents, generating and validating answer..."):
                response: Dict[str, Any] = run_llm(
                    prompt,
                    thread_id=st.session_state.thread_id
                )

            answer = (
                str(response.get("answer", "")).strip()
                or "No answer returned."
            )

            sources = _format_sources(
                response.get("context", [])
            )

            grounded = response.get("grounded")

            retries = response.get("retries", 0)

            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")


            if grounded is True:
                st.success(f"Answer validated | Retries: {retries}")

            elif grounded is False:
                st.warning("The answer could not pass validation.")

            st.session_state.chats.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "grounded": grounded,
                    "retries": retries
                }
            )

        except Exception as e:
            st.error("Failed to generate a response.")
            st.exception(e)