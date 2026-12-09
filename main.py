from typing import List, Any
import streamlit as st
import uuid
from pathlib import Path

from retrieval import run_llm, clear_history, get_doc_metadata


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "Daniel Karimi CV.pdf"



def _format_sources(context_docs: List[Any]) -> List[str]:
    sources = []

    for doc in context_docs:
        metadata = get_doc_metadata(doc)
        source = str(metadata.get("source", "Unknown"))

        if source not in sources:
            sources.append(source)

    return sources


def is_presentation_request(prompt: str) -> bool:
    prompt = prompt.lower()

    presentation_terms = (
        "powerpoint",
        "power point",
        "ppt",
        "pptx",
        "presentation",
        "slides"
    )

    action_terms = (
        "create",
        "make",
        "generate",
        "build",
        "turn",
        "convert"
    )

    return (
        any(term in prompt for term in presentation_terms)
        and any(term in prompt for term in action_terms)
    )



st.set_page_config(page_title="Chat With Resume", layout="centered")

st.title("Chat With Resume")
st.subheader("AI Application Developer | Python · RAG · AWS · Full Stack")
st.markdown("""
I'm a developer focused on building **AI-powered applications using Python**,
with experience in Retrieval-Augmented Generation (RAG), AWS, and full-stack
web development.

---

**Technical Skills**

- **AI & Machine Learning:** Python, RAG applications, NLP, machine learning, Google Colab.
- **Cloud & Backend:** AWS, Node.js.
- **Frontend & Database:** HTML, CSS, JavaScript, MongoDB.

**Projects & Experience**

- **32 GitHub repositories** showcasing advanced projects across AI, machine learning, backend development, and full-stack applications.
- **Agentic RAG Resume Chatbot:** Retrieves information from my resume PDF and all 32 GitHub repositories, including individual file contents.
- **Multi-stage AI Validation:** Generated answers undergo two evaluation stages: hallucination detection (factual grounding) and question relevance. Failed evaluations trigger regeneration, with up to two retries.
- **Machine Learning & NLP:** Developed and trained machine learning and NLP models using both Python and Node.js, working with Google Colab and VS Code.

---

**Explore My Experience**

Ask questions about my technical skills, projects, technologies, development experience, and GitHub repositories. The chatbot retrieves relevant information to provide answers grounded in my actual work.
""")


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
    if st.button("Clear Chat", width="stretch"):
        clear_history(st.session_state.thread_id)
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
    st.divider()



    st.subheader("RAG Architecture")

    AGENT_GRAPH_PATH = BASE_DIR / "agent_graph.png"
    VALIDATION_GRAPH_PATH = BASE_DIR / "validation_graph.png"
    PRESENTATION_GRAPH_PATH = BASE_DIR / "presentation_graph.png"

    # Agent graph
    if AGENT_GRAPH_PATH.exists():
        st.image(
            str(AGENT_GRAPH_PATH),
            caption="Agentic Retrieval Workflow",
            width="stretch"
        )
    else:
        st.warning("Agent Graph visualization not found.")

    st.divider()

    # Validation graph
    if VALIDATION_GRAPH_PATH.exists():
        st.image(
            str(VALIDATION_GRAPH_PATH),
            caption="Answer Validation Workflow",
            width="stretch"
        )
    else:
        st.warning("Validation Graph visualization not found.")

    st.divider()

    # Presentation graph
    if PRESENTATION_GRAPH_PATH.exists():
        st.image(
            str(PRESENTATION_GRAPH_PATH),
            caption="PowerPoint Generation Workflow",
            width="stretch"
        )
    else:
        st.warning(
            "Presentation Graph visualization not found."
        )
    st.divider()



    st.subheader("Connect")
    st.markdown("""
    <style>
    .full-width-link {
        display: block;
        width: 100%;
        padding: 10px 12px;
        border-radius: 6px;
        text-decoration: none !important;
        color: inherit !important;
        transition: background-color 0.2s ease, padding-left 0.2s ease;
    }

    .full-width-link:hover {
        background-color: rgba(128, 128, 128, 0.18);
        padding-left: 18px;
    }
    </style>

    <a class="full-width-link"
       href="https://github.com/dnlkrm509"
       target="_blank">
       GitHub ↗
    </a>

    <a class="full-width-link"
       href="mailto:danialkarimi109@gmail.com">
       Email Me ✉
    </a>
    """, unsafe_allow_html=True)
    st.divider()


    if PDF_PATH.exists():
        with open(PDF_PATH, "rb") as pdf:
            st.download_button(
                label="Download Resume",
                data=pdf.read(),
                file_name=PDF_PATH.name,
                mime="application/pdf",
                width="stretch"
            )
    else:
        st.error("Resume PDF is currently unavailable.")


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
            with st.status(
                    "Running RAG pipeline...",
                    expanded=True
            ) as status:
                progress_container = st.container()


                def show_progress(message):
                    progress_container.write(f"⏳ {message}")


                presentation_requested = is_presentation_request(prompt)
                st.write(
                    "Presentation requested:",
                    presentation_requested
                )

                response = run_llm(
                    prompt,
                    thread_id=st.session_state.thread_id,
                    progress_callback=show_progress,
                    presentation_requested=presentation_requested,
                    presentation_request=prompt
                )

                status.update(
                    label="RAG pipeline completed!",
                    state="complete",
                    expanded=False
                )

            timings = response.get("timings", {})
            total_time = response.get("total_time", 0)

            answer = (
                str(response.get("answer", "")).strip()
                or "No answer returned."
            )

            sources = _format_sources(
                response.get("context", [])
            )

            grounded = response.get("grounded")
            retries = response.get("retries", 0)

            presentation_path = response.get("presentation_path")
            presentation_error = response.get("presentation_error")


            with st.expander("Performance Metrics"):
                st.metric(
                    "Total execution time",
                    f"{total_time:.2f} seconds"
                )

                for stage, elapsed in timings.items():
                    st.write(f"**{stage}**")

                    st.progress(
                        min(elapsed / max(total_time, 0.001), 1.0)
                    )

                    st.caption(f"{elapsed:.2f} seconds")

            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")


            if grounded is True:
                if presentation_requested:
                    if presentation_path:
                        pptx_path = Path(presentation_path)

                        if pptx_path.is_file():
                            with open(pptx_path, "rb") as pptx_file:
                                st.download_button(
                                    label="📥 Download Daniel's Experience PowerPoint",
                                    data=pptx_file.read(),
                                    file_name="Daniel_Karimi_Experience.pptx",
                                    mime=(
                                        "application/vnd.openxmlformats-officedocument."
                                        "presentationml.presentation"
                                    ),
                                    key=f"download_{pptx_path.stem}",
                                    use_container_width=True
                                )

                        else:
                            st.error("PowerPoint file does not exist.")

                    elif presentation_error:
                        st.error(
                            f"PowerPoint generation failed: {presentation_error}"
                        )

                    else:
                        st.warning("No PowerPoint was generated.")


                st.success(f"Answer validated | Retries: {retries}")

                with st.expander("AI Validation Details"):
                    st.write("Hallucination detection: Passed")
                    st.write("Question relevance: Passed")

            elif grounded is False:
                st.warning("The answer could not pass validation.")


            st.session_state.chats.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "grounded": grounded,
                    "retries": retries,
                    "presentation_path": presentation_path
                }
            )


        except Exception as e:
            st.error(
                "Something went wrong while generating your answer."
            )
            st.exception(e)