"""Download, parse, index, and embed FinanceBench 10-K PDFs."""
import re
import urllib.request
from pathlib import Path

from finagent.db import store
from finagent.ingest.embeddings import embed_texts
from finagent.ingest.indexer import index_document

DOCS = ["AMD_2022_10K", "AMERICANEXPRESS_2022_10K", "BOEING_2022_10K",
        "PEPSICO_2022_10K", "AMCOR_2023_10K", "3M_2022_10K", "AES_2022_10K",
        "BESTBUY_2023_10K", "CVSHEALTH_2022_10K", "JOHNSON_JOHNSON_2022_10K"]

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"
DATA = Path("data")
_NAME_RE = re.compile(r"^(.+)_(\d{4})_(10K)$")


def embed_missing(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT id, content FROM chunks WHERE embedding IS NULL")
        rows = cur.fetchall()
    print(f"  embedding {len(rows)} chunks...")
    for i in range(0, len(rows), 100):
        batch = rows[i:i + 100]
        vectors = embed_texts([r[1] for r in batch], input_type="document")
        with conn.cursor() as cur:
            cur.executemany("UPDATE chunks SET embedding = %s WHERE id = %s",
                            list(zip(vectors, [r[0] for r in batch])))


def main() -> None:
    from pgvector.psycopg import register_vector
    for doc_name in DOCS:
        company, year, doc_type = _NAME_RE.match(doc_name).groups()
        pdf_path = DATA / f"{doc_name}.pdf"

        with store.get_conn() as conn:
            register_vector(conn)
            if store.resolve_document_id(conn, doc_name):
                print(f"[skip] {doc_name} already indexed")
                continue
            if not pdf_path.exists():
                print(f"[download] {doc_name}")
                urllib.request.urlretrieve(f"{RAW}/{doc_name}.pdf", pdf_path)
            print(f"[index] {doc_name}")
            index_document(str(pdf_path), company=company,
                           doc_type=doc_type, fiscal_year=int(year))
            embed_missing(conn)
    print("done")


if __name__ == "__main__":
    main()