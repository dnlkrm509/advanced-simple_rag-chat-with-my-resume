from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

# MODEL = "qwen3:8b" # ollama
MODEL = "openai/gpt-oss-120b" # groq
# MODEL = "gpt-6.2-sol" # openai

llm = init_chat_model(model=MODEL, model_provider="groq", max_tokens=1024)


class GradeHallucination(BaseModel):
    binary_score: bool = Field(
        description="True if the answer is supported by the documents."
    )


class GradeAnswer(BaseModel):
    binary_score: bool = Field(
        description="True if the answer adequately addresses the question."
    )


# Use the same model as your agent
grader_llm = llm.with_structured_output(GradeHallucination)

hallucination_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a hallucination grader.

        Determine whether the generated answer is supported
        by the retrieved documents.

        Return True only if the factual claims in the answer
        are supported by the documents.
        """
    ),
    (
        "human",
        """
        Retrieved documents:
        {documents}

        Generated answer:
        {generation}
        """
    )
])

hallucination_grader = (
    hallucination_prompt | grader_llm
)


answer_llm = llm.with_structured_output(GradeAnswer)

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an answer quality grader.

        Determine whether the generated answer adequately
        addresses the user's question.

        Return True if the question is answered.
        Otherwise return False.
        """
    ),
    (
        "human",
        """
        User question:
        {question}

        Generated answer:
        {generation}
        """
    )
])

answer_grader = answer_prompt | answer_llm