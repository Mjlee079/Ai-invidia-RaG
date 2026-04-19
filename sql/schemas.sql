-- ============================================================
-- DATA WAREHOUSE SCHEMAS
-- Complete PostgreSQL Data Warehouse for RAG/AI System
-- ============================================================

-- Create schemas for data warehouse architecture
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS transform;
CREATE SCHEMA IF NOT EXISTS warehouse;
CREATE SCHEMA IF NOT EXISTS analytics;
CREATE SCHEMA IF NOT EXISTS rag;

-- ============================================================
-- STAGING SCHEMA - Raw data ingestion layer (ELT source)
-- ============================================================

-- Staging: Raw document metadata
CREATE TABLE IF NOT EXISTS staging.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_file VARCHAR(500) NOT NULL,
    file_type VARCHAR(50) NOT NULL,
    file_size_bytes BIGINT,
    ingested_at TIMESTAMP DEFAULT NOW(),
    raw_content TEXT,
    metadata JSONB DEFAULT '{}',
    checksum VARCHAR(64),
    status VARCHAR(20) DEFAULT 'pending' -- pending, validated, error
);

-- Staging: Source system tracking
CREATE TABLE IF NOT EXISTS staging.source_systems (
    id SERIAL PRIMARY KEY,
    source_name VARCHAR(100) UNIQUE NOT NULL,
    source_type VARCHAR(50), -- file, api, database, stream
    connection_config JSONB,
    last_sync_at TIMESTAMP,
    sync_status VARCHAR(20) DEFAULT 'idle'
);

-- Staging: Data quality checks log
CREATE TABLE IF NOT EXISTS staging.data_quality_log (
    id SERIAL PRIMARY KEY,
    table_name VARCHAR(100),
    check_type VARCHAR(50),
    check_value JSONB,
    passed BOOLEAN,
    error_message TEXT,
    checked_at TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- TRANSFORM SCHEMA - Data cleaning and transformation layer
-- ============================================================

-- Transform: Cleaned and processed documents
CREATE TABLE IF NOT EXISTS transform.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    staging_id UUID REFERENCES staging.documents(id),
    source_file VARCHAR(500),
    file_type VARCHAR(50),
    title VARCHAR(500),
    cleaned_content TEXT,
    language VARCHAR(10),
    char_count INTEGER,
    word_count INTEGER,
    extracted_at TIMESTAMP DEFAULT NOW(),
    quality_score DECIMAL(5,2),
    transform_status VARCHAR(20) DEFAULT 'pending'
);

-- Transform: Extracted entities
CREATE TABLE IF NOT EXISTS transform.entities (
    id SERIAL PRIMARY KEY,
    document_id UUID REFERENCES transform.documents(id),
    entity_type VARCHAR(50), -- person, organization, location, date, etc.
    entity_value TEXT,
    confidence_score DECIMAL(5,2),
    extracted_at TIMESTAMP DEFAULT NOW()
);

-- Transform: Data quality metrics
CREATE TABLE IF NOT EXISTS transform.quality_metrics (
    id SERIAL PRIMARY KEY,
    source_table VARCHAR(100),
    row_count INTEGER,
    null_percent DECIMAL(5,2),
    duplicate_count INTEGER,
    freshness_days INTEGER,
    computed_at TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- WAREHOUSE SCHEMA - Business-ready data marts
-- ============================================================

-- Warehouse: Document dimension
CREATE TABLE IF NOT EXISTS warehouse.dim_document (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_file VARCHAR(500),
    file_type VARCHAR(50),
    title VARCHAR(500),
    language VARCHAR(10),
    char_count INTEGER,
    word_count INTEGER,
    quality_score DECIMAL(5,2),
    is_active BOOLEAN DEFAULT true,
    valid_from TIMESTAMP DEFAULT NOW(),
    valid_to TIMESTAMP DEFAULT '9999-12-31'
);

-- Warehouse: Time dimension
CREATE TABLE IF NOT EXISTS warehouse.dim_time (
    id SERIAL PRIMARY KEY,
    date_value DATE UNIQUE,
    year INTEGER,
    quarter INTEGER,
    month INTEGER,
    week INTEGER,
    day_of_week INTEGER,
    day_name VARCHAR(20),
    is_weekend BOOLEAN
);

-- Warehouse: Source dimension
CREATE TABLE IF NOT EXISTS warehouse.dim_source (
    id SERIAL PRIMARY KEY,
    source_name VARCHAR(100),
    source_type VARCHAR(50),
    is_active BOOLEAN DEFAULT true
);

-- Warehouse: Document fact table
CREATE TABLE IF NOT EXISTS warehouse.fact_document_processing (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES warehouse.dim_document(id),
    source_id INTEGER REFERENCES warehouse.dim_source(id),
    time_id INTEGER REFERENCES warehouse.dim_time(id),
    processing_time_ms INTEGER,
    chunk_count INTEGER,
    embedding_count INTEGER,
    error_count INTEGER,
    processed_at TIMESTAMP DEFAULT NOW()
);

-- Warehouse: RAG query facts
CREATE TABLE IF NOT EXISTS warehouse.fact_rag_queries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text TEXT,
    document_id UUID REFERENCES warehouse.dim_document(id),
    response_text TEXT,
    retrieval_score DECIMAL(5,4),
    latency_ms INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- ANALYTICS SCHEMA - OLAP and reporting
-- ============================================================

-- Analytics: Daily processing summary
CREATE TABLE IF NOT EXISTS analytics.daily_processing_summary (
    id SERIAL PRIMARY KEY,
    report_date DATE,
    total_documents INTEGER,
    total_chunks INTEGER,
    avg_processing_time_ms INTEGER,
    total_errors INTEGER,
    error_rate DECIMAL(5,4),
    generated_at TIMESTAMP DEFAULT NOW()
);

-- Analytics: Query performance
CREATE TABLE IF NOT EXISTS analytics.query_performance (
    id SERIAL PRIMARY KEY,
    query_date TIMESTAMP,
    avg_latency_ms INTEGER,
    p50_latency_ms INTEGER,
    p95_latency_ms INTEGER,
    p99_latency_ms INTEGER,
    total_queries INTEGER
);

-- ============================================================
-- RAG SCHEMA - Vector store and RAG-specific data
-- ============================================================

-- RAG: Document chunks with embeddings
CREATE TABLE IF NOT EXISTS rag.document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES transform.documents(id),
    chunk_index INTEGER,
    chunk_text TEXT NOT NULL,
    embedding VECTOR(1536), -- NVIDIA embedding dimension
    char_start INTEGER,
    char_end INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

-- RAG: Vector store metadata
CREATE TABLE IF NOT EXISTS rag.vector_store (
    id SERIAL PRIMARY KEY,
    chunk_id UUID REFERENCES rag.document_chunks(id),
    model_name VARCHAR(100),
    embedding_dimension INTEGER,
    indexed_at TIMESTAMP DEFAULT NOW(),
    is_active BOOLEAN DEFAULT true
);

-- RAG: Query history
CREATE TABLE IF NOT EXISTS rag.query_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text TEXT,
    top_k INTEGER,
    results JSONB,
    response_text TEXT,
    latency_ms INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- INDEXES FOR PERFORMANCE
-- ============================================================

CREATE INDEX idx_staging_docs_status ON staging.documents(status);
CREATE INDEX idx_staging_docs_ingested ON staging.documents(ingested_at);

CREATE INDEX idx_transform_docs_status ON transform.documents(transform_status);
CREATE INDEX idx_transform_docs_source ON transform.documents(source_file);

CREATE INDEX idx_rag_chunks_document ON rag.document_chunks(document_id);
CREATE INDEX idx_rag_chunks_embedding ON rag.document_chunks USING ivfflat (embedding vector_cosine_ops)
  WITH (lists = 100);

CREATE INDEX idx_warehouse_fact_time ON warehouse.fact_document_processing(time_id);
CREATE INDEX idx_warehouse_fact_doc ON warehouse.fact_document_processing(document_id);

-- ============================================================
-- FUNCTIONS FOR DATA OPERATIONS
-- ============================================================

-- Function to update time dimension
CREATE OR REPLACE FUNCTION warehouse.update_dim_time(start_date DATE, end_date DATE)
RETURNS void AS $$
DECLARE
    d DATE;
BEGIN
    FOR d IN SELECT generate_series(start_date, end_date, '1 day')::DATE LOOP
        INSERT INTO warehouse.dim_time (date_value, year, quarter, month, week, day_of_week, day_name, is_weekend)
        VALUES (d, EXTRACT(YEAR FROM d), EXTRACT(QUARTER FROM d), EXTRACT(MONTH FROM d),
                EXTRACT(WEEK FROM d), EXTRACT(DOW FROM d), TO_CHAR(d, 'Day'), EXTRACT(DOW FROM d) IN (0,6))
        ON CONFLICT (date_value) DO NOTHING;
    END LOOP;
END;
$$ LANGUAGE plpgsql;