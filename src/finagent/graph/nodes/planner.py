"""Node: decide whether computation is needed and plan it"""
from pydantic import BaseModel, Field

from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState

SYSTEM = """Decide whether answering the question requires arithmetic on \
the evidence figures (ratios, growth rates, differences, sums). \
If yes, write a short numbered plan referencing evidence values verbatim. \
Direct lookups (the figure is already in the evidence) need no calculation."""

class CalcPlan(BaseModel):

    needs_calculation: bool = Field(description="True only if arithmetic "
                                                "beyond direct lookup is needed")
    plan: str = Field(default="", description="Numbered steps, e.g. "
                                              "'1. services_pct = 78129 / 394328 * 100'")

def plan_computation(state: AgentState) -> dict:
    evidence_text = "\n".join(
        f"- {e.label}: {e.value} {e.unit or ''}" for e in state.evidence
    )
    llm = get_llm("strong").with_structured_output(CalcPlan)
    result: CalcPlan = llm.invoke([
        ("system", SYSTEM),
        ("human", f"Evidence:\n{evidence_text}\n\n"
                  f"Question: {state.question}"),
    ])
    return {"needs_calculation": result.needs_calculation, "plan": result.plan}