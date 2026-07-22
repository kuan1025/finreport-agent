"""One-off: compute embeddings for chunks that don't have one yet."""
from pgvector.psycopg import register_vector

from finagent.db import store
from finagent.ingest.embeddings import embed_texts

BATCH = 30

with store.get_conn() as conn:
    register_vector(conn)  # teach psycopg the 'vector' type
    with conn.cursor() as cur:
        cur.execute("SELECT id, content FROM chunks WHERE embedding IS NULL")
        rows = cur.fetchall()
        print(f"chunks to embed: {len(rows)}")

        for i in range(0 , len(rows), BATCH):
            batch = rows[i:i+BATCH]
            ids = [r[0] for r in batch]
            texts = [r[1] for r in batch]
            vectors = embed_texts(texts, input_type="document")
            cur.executemany(
                "UPDATE chunks SET embedding = %s WHERE id = %s",
                        list(zip(vectors, ids)))
            print(f"embedding {i + len(batch)}/{len(rows)}")