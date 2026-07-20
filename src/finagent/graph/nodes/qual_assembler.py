"""Node: answer qualitative questions directly from retrieved chunks.
No numeric evidence pipeline — the unit of answer is themes, not figures"""
from finagent.graph.llm import get_llm
from finagent.graph.nodes.assembler import AnswerDraft
from finagent.graph.state import AgentState

SYSTEM = """You are a financial analyst. Answer the question using ONLY the
provided 10-K excerpts. Summarize themes in your own words; cite pages like
(p. 14) for every claim. If the excerpts don't cover the question, set
refused=true. Respond only with a JSON object matching the schema."""

def assemble_qualitative(state: AgentState) -> dict:
    context = "\n\n---\n\n".join(
        f"[page {c.page} | {c.section}]\n{c.content}" for c in state.chunks
    )
    llm = get_llm(state.model_tier).with_structured_output(AnswerDraft)
    draft: AnswerDraft = llm.invoke([
        ("system", SYSTEM),
        ("human", f"Excerpts:\n{context}\n\nQuestion: {state.question}"),
    ])
    return {"answer": draft.answer, "refused": draft.refused}