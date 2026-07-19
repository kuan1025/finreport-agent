CREATE EXTENSION IF NOT EXISTS vector;


CREATE TABLE documents (
    id          SERIAL PRIMARY KEY,
    company     TEXT NOT NULL,
    doc_type    TEXT NOT NULL,
    fiscal_year INT,
    source_url  TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);


CREATE TABLE chunks (
    id          SERIAL PRIMARY KEY,
    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
    section     TEXT,
    page        INT,
    content     TEXT NOT NULL,
    is_table    BOOLEAN DEFAULT FALSE,
    embedding   vector(1024),          
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX idx_chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX idx_chunks_doc ON chunks (document_id);