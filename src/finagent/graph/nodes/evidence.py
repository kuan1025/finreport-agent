"""Node: extract structured evidence from retrieved chunks"""
from pydantic import BaseModel, Field

from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState, Evidence

SYSTEM = """You are a meticulous financial data extractor. From the given 10-k, 
extract every figure that could help answer the question. Only extract figures 
that literally appear in the excerpts. Copy page numbers from the excerpts
headers exactly. """

class EvidenceList(BaseModel):
    """Container: structured output needs a top-level object, not a bare list """
    items: list[Evidence] = Field(description="All relevant extracted figures")

def extract_evidence(state: AgentState) -> dict:
    context = "\n\n---\n\n".join(
        f"[page {c.page} | {c.section}]\n{c.content}" for c in state.chunks
    )
    llm = get_llm(state.model_tier).with_structured_output(EvidenceList)
    result = llm.invoke([
        ("system", SYSTEM),
        ("human", f"Excerpts:\n{context}\n\nQuestion: {state.question}"),
    ])

    if not isinstance(result, EvidenceList):
        raise TypeError(f"Expected EvidenceList, got {type(result)}")

    return {"evidence": result.items}