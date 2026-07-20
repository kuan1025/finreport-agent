"""Node: compose the answer from retrieved evidence."""
from pydantic import BaseModel, Field

from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState

SYSTEM = """You are a financial analyst assistant. Answer the question \
using ONLY the evidence items provided. Every figure in your answer must \
come from an evidence item; cite its page like (p. 32). \
If the evidence is insufficient, set refused=true and explain briefly.
A computed result, when present, is trusted arithmetic on the evidence"""

class AnswerDraft(BaseModel):
    refused: bool = Field(description="True if the evidence cannot support "
                                      "an answer to the question")
    answer: str = Field(description="The answer with page citations, or a "
                                    "one-sentence reason for refusal")

def assemble(state: AgentState) -> dict:
    if not state.evidence:
        return {"refused": True,
                "answer": "No supporting evidence was found in the filing."}
    if state.needs_calculation and not state.calc_result:
        return {"refused": True,
                "answer": "This question requires a calculation that "
                          "could not be completed reliably."}

    evidence_text = "\n".join(
         f"- {e.label}: {e.value} {e.unit or ''} (p. {e.page}) "
         f"| quote: \"{e.quote}\""
         for e in state.evidence
    )
    calc_text = (f"\n\nComputed result (from verified Python execution):\n"
                 f"{state.calc_result}\nplan: {state.plan}"
                 if state.calc_result else "")
    llm = get_llm(state.model_tier).with_structured_output(AnswerDraft)
    draft: AnswerDraft = llm.invoke([
        ("system", SYSTEM),
        ("human", f"Evidence:\n{evidence_text}\n\n Calculation: \n{calc_text}\n\n Question: {state.question}"),
    ])
    return {"answer": draft.answer, "refused": draft.refused}