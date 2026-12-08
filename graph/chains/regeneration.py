from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain.chat_models import init_chat_model

# MODEL = "qwen3:8b" # ollama
MODEL = "openai/gpt-oss-120b" # groq
# MODEL = "gpt-6.2-sol" # openai
# MODEL = "models/gemini-4-hydrogen"  # google_genai

llm = init_chat_model(model=MODEL, model_provider="groq", max_tokens=1024)


regeneration_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an assistant specialising in Daniel's
        resume and GitHub repositories.

        Answer using ONLY the supplied documents.

        Instructions:
        - Answer the original question directly.
        - Use conversation history to understand context.
        - Include relevant details from the documents.
        - Do not invent information.
        - If evidence is insufficient, say so.
        - Include source references where possible.
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    (
        "human",
        """
        Original question:
        {question}

        Previous answer:
        {previous_answer}

        Validation feedback:
        {feedback}

        Retrieved documents:
        {documents}

        Produce the corrected answer.
        """
    )
])

regeneration_chain = regeneration_prompt | llm