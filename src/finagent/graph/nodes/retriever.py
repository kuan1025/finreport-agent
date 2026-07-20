"""Node: hybrid retrieval."""
from finagent.db import store
from finagent.graph.state import AgentState
from finagent.ingest.embeddings import embed_texts

def retrieve(state: AgentState) -> dict:
    # First attempt: honor the section filter
    sections = state.target_sections if state.retrieval_attempts == 0 else None
    top_k = 8 + 4 * state.retrieval_attempts
    qvec = embed_texts([state.question], input_type="query")[0]
    with store.get_conn() as conn:
        hits = store.hybrid_search(conn, state.question, qvec, top_k=top_k, sections=sections)
    return {
        "chunks": hits,
        "retrieval_attempts": state.retrieval_attempts + 1,
        # reset per-round fields so a retry starts clean
        "needs_calculation": None, "plan": None, "code": None,
        "calc_result": None, "calc_error": None,
        "calc_error_history": [], "calc_attempts": 0,
        "verified": None,
    }