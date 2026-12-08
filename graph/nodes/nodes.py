
from graph.chains.graders import (
    answer_grader,
    hallucination_grader
)
from graph.chains.regeneration import regeneration_chain
from graph.utils import extract_text
from graph.state import RAGState


def grade_hallucination(state: RAGState):
    score = hallucination_grader.invoke({
        "documents": state["documents"],
        "generation": state["generation"]
    })

    feedback = ""

    if not score.binary_score:
        feedback = """
        Your previous answer was not fully supported
        by the retrieved documents.

        Correct the answer using ONLY the retrieved
        evidence. Remove unsupported claims.
        """

    return {
        "hallucination_passed": score.binary_score,
        "feedback": feedback
    }


def grade_relevance(state: RAGState):
    score = answer_grader.invoke({
        "question": state["question"],
        "generation": state["generation"]
    })

    feedback = ""

    if not score.binary_score:
        feedback = """
        Your previous answer did not adequately
        address the user's question.

        Provide a complete and direct answer using
        the retrieved evidence. Do not invent facts.
        """

    return {
        "relevance_passed": score.binary_score,
        "validation_passed": (
            state["hallucination_passed"]
            and score.binary_score
        ),
        "feedback": feedback
    }


def retry_check(state: RAGState):
    return {}


def regenerate(state: RAGState):
    response = regeneration_chain.invoke({
        "chat_history": state.get("chat_history", []),
        "question": state["question"],
        "previous_answer": state["generation"],
        "feedback": state["feedback"],
        "documents": state["documents"]
    })

    return {
        "generation": extract_text(response),
        "retries": state["retries"] + 1,
        "validation_passed": False
    }


def route_hallucination(state: RAGState):
    if state["hallucination_passed"]:
        return "relevance"

    return "retry_check"


def route_relevance(state: RAGState):
    if state["relevance_passed"]:
        return "success"

    return "retry_check"


def route_retry(state: RAGState):
    if state["retries"] < state["max_retries"]:
        return "regenerate"

    return "failure"