from pydantic import BaseModel, Field, ConfigDict
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

# Use a separate model for structured-output grading.
# This model must support the required structured-output method.


#### You may need to change the structured-output method depending on the provider.
### Provider compatibility
## Provider
#
# 1. Groq (gpt-oss-20b)
# Structured output: Yes
# Recommended method: json_schema
#
# 2. OpenAI
# Structured output: Yes, for supported models
# Recommended method: json_schema
#
# 3. Ollama
# Structured output: Depends on model and integration
# Recommended method: Test json_schema or function_calling



# MODEL_PROVIDER = "ollama"
# MODEL = "qwen3:8b" # ollama


MODEL_PROVIDER = "groq"
MODEL = "qwen/qwen3.8-27b" # groq


# MODEL_PROVIDER = "openai"
# MODEL = "gpt-6.2-sol" # openai

# MODEL_PROVIDER = "google_genai"
# MODEL = "models/gemini-3.5-flash-lite"  # google_genai

llm = init_chat_model(model=MODEL, model_provider=MODEL_PROVIDER, max_tokens=256)


class GradeHallucination(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binary_score: bool = Field(
        description=(
            "True if the generated answer is fully supported "
            "by the retrieved documents. False otherwise."
        )
    )


# Use the same model as your agent
structured_llm_hallucination = llm.with_structured_output(
    GradeHallucination,
    # method="json_schema"
)

hallucination_system = """
You are a hallucination grader.

Your task is to determine whether the generated answer
is supported by the retrieved documents.

Rules:

1. Check every factual claim in the generated answer.
2. Return True if the factual claims are supported by
   the retrieved documents.
3. Return False if the answer contains unsupported facts.
4. Do not use external knowledge.
"""

hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system", hallucination_system),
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
    hallucination_prompt | structured_llm_hallucination
)




class GradeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binary_score: bool = Field(
        description=(
            "True if the answer directly and adequately "
            "addresses the question, including when it "
            "appropriately explains insufficient evidence."
        )
    )

    reason: str = Field(
        description="Explain why the answer passed or failed."
    )


structured_llm_answer = llm.with_structured_output(
    GradeAnswer,
    # method="json_schema"
)


answer_system = """
You are an answer quality grader.

Evaluate whether the generated answer adequately
addresses the user's question.

Rules:

1. The answer must directly address the question.

2. An answer does not need to include every detail
   to be considered relevant.

3. If the retrieved documents do not contain enough
   information, an explicit explanation of this
   limitation is a valid answer.

4. Do not penalise an answer for refusing to invent
   information.

5. Do not require information that the user did
   not ask for.

6. Return True when the answer adequately addresses
   the question.
"""

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", answer_system),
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

answer_grader = (
    answer_prompt | structured_llm_answer
)