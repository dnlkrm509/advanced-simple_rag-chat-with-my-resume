from pydantic import BaseModel, Field, ConfigDict
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model


#### You may need to change the structured-output method depending on the provider.
### Provider compatibility
## Provider
#
# 1. Groq (gpt-oss-120b)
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
MODEL = "openai/gpt-oss-120b" # groq


# MODEL_PROVIDER = "openai"
# MODEL = "gpt-6.2-sol" # openai

llm = init_chat_model(model=MODEL, model_provider=MODEL_PROVIDER, max_tokens=1024)


class GradeHallucination(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binary_score: bool = Field(
        description=(
            "True if the generated answer is fully supported "
            "by the retrieved documents. False otherwise."
        )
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

# Use the same model as your agent
structured_llm_hallucination = llm.with_structured_output(
    GradeHallucination,
    method="json_schema",
    strict=True
)


hallucination_grader = (
    hallucination_prompt | structured_llm_hallucination
)




class GradeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binary_score: bool = Field(
        description=(
            "True if the answer adequately addresses "
            "the user's question. False otherwise."
        )
    )


structured_llm_answer = llm.with_structured_output(
    GradeAnswer,
    method="json_schema",
    strict=True
)


answer_system = """
You are an answer quality grader.

Your task is to determine whether the generated answer
adequately addresses the user's question.

Rules:

1. Check whether the answer directly addresses the question.
2. Check whether the answer provides sufficient information.
3. Return True if the answer adequately resolves the question.
4. Return False otherwise.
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