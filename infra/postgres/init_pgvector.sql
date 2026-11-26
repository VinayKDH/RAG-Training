-- Enterprise Multi-Tenant pgvector Reference Schema with Row-Level Security (RLS)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    classification TEXT NOT NULL DEFAULT 'internal',
    allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['employee'],
    section_path TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    contextualized_content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding vector(1536),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Composite B-Tree + GIN indexes for pre-filtered RBAC & Lexical Search
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_class ON knowledge_chunks (tenant_id, classification);
CREATE INDEX IF NOT EXISTS idx_chunks_allowed_roles ON knowledge_chunks USING GIN (allowed_roles);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON knowledge_chunks USING GIN (tsv);

-- HNSW Approximate Nearest Neighbor Index (Cosine Distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON knowledge_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

-- Row-Level Security for Defense-in-Depth Multi-Tenancy
ALTER TABLE knowledge_chunks ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation_policy ON knowledge_chunks
    USING (tenant_id = current_setting('app.current_tenant', true));
