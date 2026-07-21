"""Node: compose the answer from retrieved evidence."""
from typing import Optional

from pydantic import BaseModel, Field

from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState

SYSTEM = """You are a financial analyst assistant. Answer the question 
using ONLY the evidence items provided. Every figure in your answer must 
come from an evidence item; cite its page like (p. 32). 
If the evidence is insufficient, set refused=true and explain briefly.
A computed result, when present, is trusted arithmetic on the evidence. 
If the evidence covers the relevant disclosure and shows that something does
NOT exist, answer "none" affirmatively — that is an answer, not a refusal.
If the question asks about a specific metric (e.g. gross margin, operating
margin) and the evidence shows the company's financial statements do NOT
present that metric, do not refuse and do not guess: state affirmatively that
the company does not report this metric, and briefly note why its statement
structure differs (e.g. financial-services firms present net interest income
and provisions rather than gross margin). This is a correct, complete answer.
"""

class AnswerDraft(BaseModel):
    refused: bool = Field(description="True if the evidence cannot support "
                                      "an answer to the question")
    answer: str = Field(description="The answer with page citations, or a "
                                    "one-sentence reason for refusal")
    missing: Optional[str] = Field(
        default=None,
        description="If refused for lack of a specific figure, a short noun "
                    "phrase naming it, e.g. 'capital expenditures'")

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
    return {"answer": draft.answer, "refused": draft.refused, "missing_info": draft.missing}