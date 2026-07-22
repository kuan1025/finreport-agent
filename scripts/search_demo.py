"""Manual smoke test for full-text search."""
from finagent.db import store
from finagent.ingest.embeddings import embed_texts

QUERIES = [
    "total net sales",
    "gross margin",
    "share repurchase program",
    "how much money did Apple make",
]

def show(label: str, hits: list[store.SearchHit]) -> None:
    print(f"--- {label} ---")
    if not hits:
        print("(no results)")
    for h in hits:
        preview = h.content[:110].replace("\n", " ")
        print(f"[p{h.page} | {h.section} | table={h.is_table} "
              f"| {h.score:.3f}] {preview}")



with store.get_conn() as conn:
    for q in QUERIES:
        print(f"\n========== query: {q!r} ==========")
        show("keyword", store.fulltext_search(conn, q, top_k=3))
        qvec = embed_texts([q], input_type="query")[0]
        show("vector", store.vector_search(conn, qvec, top_k=3))
        show("hybrid", store.hybrid_search(conn, q, qvec, top_k=3))

