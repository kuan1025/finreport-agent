"""Node: verify the answer against the extracted evidence"""
from pydantic import BaseModel, Field

from finagent.config import get_settings
from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState

SYSTEM = """You are a strict fact checker. Verify that EVERY figure in the answer \
 is directly supported by at least one evidence item. \
 Do not verify reasoning quality, only figure-to-evidence support.
"""

class Verdict(BaseModel):
    verified: bool = Field(description="True only if every figure in the answer is backed by evidence")
    problems: list[str] = Field(default_factory=list,
                                description="Each unsupported figure, if any")

def verify(state: AgentState) -> dict:
    if state.refused:
        return {"verified": True}


    evidence_text = "\n".join(
        f"- {e.label}: {e.value} {e.unit or ''} (p. {e.page})"
        f"| quote: \"{e.quote}\""
        for e in state.evidence
    )

    if state.calc_result:
        evidence_text += (f"\n- Computed result (trusted arithmetic): "
                          f"{state.calc_result}")

    llm = get_llm("cheap").with_structured_output(Verdict)
    result = llm.invoke([
        ("system", SYSTEM),
        ("human", f"Evidence:\n{evidence_text}\n\nAnswer:\n{state.answer}"),
    ])

    if not isinstance(result, Verdict):
        raise TypeError(f"Expected Verdict, got {type(result)}")

    if result.verified:
        return {"verified": True}

    if state.retrieval_attempts >= get_settings().max_retrieval_attempts:
        return {"verified": False, "refused": True,
                "answer":"I cannot answer this reliably: the figures could "
                          "not be verified against the filing. "
                          f"(issues: {'; '.join(result.problems)})"}

    return {"verified": False}