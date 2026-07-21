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
        doc_id = (store.resolve_document_id(conn, state.doc_name)
                  if state.doc_name else None)
        hits = store.hybrid_search(conn, state.question, qvec, top_k=top_k, sections=sections, document_id=doc_id)
        if state.missing_info:
            # Targeted top-up: search specifically for the named gap.
            gap_vec = embed_texts([state.missing_info], input_type="query")[0]
            extra = store.hybrid_search(conn, state.missing_info, gap_vec,
                                        top_k=6, document_id=doc_id)
            seen = {h.chunk_id for h in hits}
            hits += [h for h in extra if h.chunk_id not in seen]
    return {
        "chunks": hits,
        "retrieval_attempts": state.retrieval_attempts + 1,
        # reset per-round fields so a retry starts clean
        "needs_calculation": None, "plan": None, "code": None,
        "calc_result": None, "calc_error": None,
        "calc_error_history": [], "calc_attempts": 0,
        "verified": None,
        "refused": False,
        "answer": None
    }