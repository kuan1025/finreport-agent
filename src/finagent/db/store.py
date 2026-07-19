from dataclasses import replace
from typing import Optional

import psycopg
from pgvector.psycopg import register_vector
from dataclasses import dataclass

from finagent.config import get_settings
from finagent.ingest.parser import ParsedChunk


@dataclass
class SearchHit:
    """One retrieval result with its relevance score."""
    chunk_id: int
    section: Optional[str]
    page: int
    content: str
    is_table: bool
    score: float

def fulltext_search(conn: psycopg.Connection, query: str, top_k: int = 5) -> list[SearchHit]:
    """Keyword search via PostgreSQL full-text search (tsvector)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, section, page, content, is_table,
                ts_rank(tsv , q) AS score 
            FROM chunks , websearch_to_tsquery('english', %s) AS q 
            WHERE tsv @@ q
            ORDER BY score DESC 
            LIMIT %s
            """,
            (query, top_k),
        )
        return [SearchHit(*row) for row in cur.fetchall()]

def get_conn() -> psycopg.Connection:
    return psycopg.connect(get_settings().database_url)


def insert_document(conn: psycopg.Connection, company: str, doc_type:str , fiscal_year: int) -> int:
    """Insert a document row and return its generated id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (company, doc_type, fiscal_year) 
            VALUES (%s, %s, %s)
            RETURNING id;
            """,
            (company, doc_type, fiscal_year),
        )
        return cur.fetchone()[0]

def insert_chunks(conn: psycopg.Connection, document_id: int,
                  chunks: list[ParsedChunk]) -> int:
    rows = [
        (document_id, c.section, c.page, c.content, c.is_table) for c in chunks
    ]

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (document_id, section, page, content, is_table) 
            VALUES (%s, %s, %s, %s, %s)
            """,
            rows,
        )
        return len(rows)

def vector_search(conn: psycopg.Connection, query_vector: list[float],top_k: int = 5 ) -> list[SearchHit]:
    """Semantic search via pgvector cosine distance"""
    register_vector(conn)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, section, page, content, is_table,
            1- (embedding <=> %s::vector) AS score 
            FROM chunks 
            WHERE embedding IS NOT NULL 
            ORDER BY embedding  <=> %s::vector
            LIMIT %s
            """,
            (query_vector, query_vector, top_k),
        )
        return [SearchHit(*row) for row in cur.fetchall()]


def hybrid_search(conn: psycopg.Connection, query: str,
                  query_vector: list[float], top_k: int = 8,
                  k_rrf: int = 60) -> list[SearchHit]:
    """Fuse keyword and vector results via Reciprocal Rank Fusion."""
    keyword_hits = fulltext_search(conn, query, top_k=20)
    vector_hits = vector_search(conn, query_vector, top_k=20)

    scores: dict[int, float] = {}
    by_id: dict[int , SearchHit] = {}
    for hits in (keyword_hits, vector_hits):
        for rank, hit in enumerate(hits, start=1):
            # Reciprocal Rank Fusion (1 / Rank + 1)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (k_rrf + rank)
            by_id[hit.chunk_id] = hit

    best = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [replace(by_id[cid], score=fused) for cid, fused in best]