"""Indexing pipeline: parse a PDF and load it into the database."""
from finagent.db import store
from finagent.ingest.parser import parse_pdf

def index_document(pdf_path: str, company: str, doc_type: str, fiscal_year: int) -> int:
    chunks = parse_pdf(pdf_path)

    with store.get_conn() as conn:
        doc_id = store.insert_document(conn, company, doc_type, fiscal_year)
        n = store.insert_chunks(conn, doc_id, chunks)

    print(f"indexed document_id={doc_id} : {n} chunks")
    return n

