"""Node: hybrid retrieval."""
from finagent.db import store
from finagent.graph.state import AgentState
from finagent.ingest.embeddings import embed_texts

def retrieve(state: AgentState) -> dict:
    attempt = state.retrieval_attempts + 1
    top_k = 8 + 4 * state.retrieval_attempts
    qvec = embed_texts([state.question], input_type="query")[0]
    with store.get_conn() as conn:
        hits = store.hybrid_search(conn, state.question, qvec, top_k=top_k)
    return {"chunks": hits, "retrieval_attempts": attempt}