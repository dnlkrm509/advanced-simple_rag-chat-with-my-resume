from typing import List, Dict, Any
import streamlit as st
import uuid


from retrieval import run_llm, clear_history



def _format_sources(context_docs: List[Any]) -> List[str]:
    return [
        str(meta.get("source", "Unknown"))
        for doc in context_docs
        if ( meta:= (getattr(doc, "metadata", None) or {})) is not None
    ]


if 'thread_id' not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

st.set_page_config(page_title="Chat With Resume", layout="centered")
st.title("Chat With Resume")

with st.sidebar:
    st.subheader("States")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.pop("chats", None)
        clear_history(st.session_state.thread_id)

if "chats" not in st.session_state:
    st.session_state["chats"] = [
        {
            "role": "assistant",
            "content": "Ask me anything about Daniel's resume. I’ll retrieve relevant context and cite sources.",
            "sources": []
        }
    ]


for chat in st.session_state.chats:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])
        if chat.get("sources"):
            with st.expander("Sources"):
                for s in chat["sources"]:
                    st.markdown(f"- {s}")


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


    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving docs and generating answer..."):
                response: Dict[str, Any] = run_llm(prompt, thread_id=st.session_state.thread_id)
                answer = str(response.get("answer", "")).strip() or "No answer returned."
                sources = _format_sources(response.get("context", []))

                st.markdown(answer)
                if sources:
                    with st.expander("Sources"):
                        for s in sources:
                            st.markdown(f"- {s}")


                st.session_state.chats.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )
        except Exception as e:
            st.error("Failed to generate a response.")
            st.exception(e)