"""Node: answer qualitative questions directly from retrieved chunks.
No numeric evidence pipeline — the unit of answer is themes, not figures"""
from finagent.graph.llm import get_llm
from finagent.graph.nodes.assembler import AnswerDraft
from finagent.graph.state import AgentState

SYSTEM = """You are a financial analyst. Answer the question using ONLY the
provided 10-K excerpts. Summarize themes in your own words; cite pages like
(p. 14) for every claim. If the excerpts don't cover the question, set
refused=true. Respond only with a JSON object matching the schema. 
If the question offers a conditional branch (e.g. "if X is not a useful
metric, state that"), decide explicitly which branch applies and commit to it.
If the excerpts substantively address the topic, commit to the most
reasonable reading rather than refusing; refuse only when the excerpts
are genuinely silent on it.
If the question asks about a specific metric (e.g. gross margin, operating
margin) and the evidence shows the company's financial statements do NOT
present that metric, do not refuse and do not guess: state affirmatively that
the company does not report this metric, and briefly note why its statement
structure differs (e.g. financial-services firms present net interest income
and provisions rather than gross margin). This is a correct, complete answer."""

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