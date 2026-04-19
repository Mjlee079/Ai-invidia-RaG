-- ============================================================
-- ANALYTICS VIEWS
-- Reporting and OLAP views for RAG Data Warehouse
-- ============================================================

-- ============================================================
-- STAGING VIEWS
-- ============================================================

-- View: Pending documents in staging
CREATE OR REPLACE VIEW staging.pending_documents AS
SELECT
    id,
    source_file,
    file_type,
    file_size_bytes,
    ingested_at,
    metadata
FROM staging.documents
WHERE status = 'pending';

-- View: Recent ingestion errors
CREATE OR REPLACE VIEW staging.ingestion_errors AS
SELECT
    id,
    source_file,
    error_message,
    ingested_at
FROM staging.data_quality_log
WHERE passed = false
ORDER BY checked_at DESC;

-- View: Staging pipeline status
CREATE OR REPLACE VIEW staging.pipeline_status AS
SELECT
    status,
    COUNT(*) as count,
    MIN(ingested_at) as oldest,
    MAX(ingested_at) as newest
FROM staging.documents
GROUP BY status;

-- ============================================================
-- TRANSFORM VIEWS
-- ============================================================

-- View: Transform layer document summary
CREATE OR REPLACE VIEW transform.document_summary AS
SELECT
    file_type,
    COUNT(*) as total_documents,
    AVG(char_count) as avg_char_count,
    AVG(word_count) as avg_word_count,
    AVG(quality_score) as avg_quality_score,
    MIN(quality_score) as min_quality,
    MAX(quality_score) as max_quality
FROM transform.documents
GROUP BY file_type;

-- View: Low quality documents needing review
CREATE OR REPLACE VIEW transform.low_quality_documents AS
SELECT
    id,
    source_file,
    title,
    quality_score,
    char_count,
    language
FROM transform.documents
WHERE quality_score < 50
ORDER BY quality_score;

-- View: Entity extraction summary
CREATE OR REPLACE VIEW transform.entity_summary AS
SELECT
    entity_type,
    COUNT(*) as total_entities,
    COUNT(DISTINCT document_id) as documents_with_entity,
    AVG(confidence_score) as avg_confidence
FROM transform.entities
GROUP BY entity_type
ORDER BY total_entities DESC;

-- ============================================================
-- WAREHOUSE VIEWS
-- ============================================================

-- View: Document processing metrics
CREATE OR REPLACE VIEW warehouse.processing_metrics AS
SELECT
    d.file_type,
    t.date_value,
    COUNT(*) as document_count,
    AVG(f.processing_time_ms) as avg_processing_time,
    SUM(f.chunk_count) as total_chunks,
    SUM(f.error_count) as total_errors
FROM warehouse.fact_document_processing f
JOIN warehouse.dim_document d ON f.document_id = d.id
JOIN warehouse.dim_time t ON f.time_id = t.id
GROUP BY d.file_type, t.date_value;

-- View: Active document inventory
CREATE OR REPLACE VIEW warehouse.document_inventory AS
SELECT
    id,
    title,
    source_file,
    file_type,
    language,
    char_count,
    word_count,
    quality_score,
    valid_from
FROM warehouse.dim_document
WHERE is_active = true
ORDER BY valid_from DESC;

-- View: RAG query performance over time
CREATE OR REPLACE VIEW warehouse.query_performance_trend AS
SELECT
    DATE(created_at) as query_date,
    COUNT(*) as total_queries,
    AVG(latency_ms) as avg_latency,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms) as p50_latency,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) as p95_latency
FROM warehouse.fact_rag_queries
GROUP BY DATE(created_at)
ORDER BY query_date DESC;

-- View: Document usage for RAG queries
CREATE OR REPLACE VIEW warehouse.document_usage AS
SELECT
    d.id,
    d.title,
    d.file_type,
    COUNT(f.id) as query_count,
    AVG(f.retrieval_score) as avg_relevance_score
FROM warehouse.dim_document d
LEFT JOIN warehouse.fact_rag_queries f ON d.id = f.document_id
GROUP BY d.id, d.title, d.file_type
ORDER BY query_count DESC;

-- ============================================================
-- ANALYTICS VIEWS
-- ============================================================

-- View: Daily processing summary
CREATE OR REPLACE VIEW analytics.daily_summary AS
SELECT
    t.date_value,
    t.day_name,
    COUNT(DISTINCT f.document_id) as documents_processed,
    SUM(f.chunk_count) as total_chunks,
    AVG(f.processing_time_ms) as avg_processing_time,
    SUM(f.error_count) as error_count,
    CASE
        WHEN COUNT(DISTINCT f.document_id) > 0
        THEN SUM(f.error_count)::DECIMAL / COUNT(DISTINCT f.document_id)
        ELSE 0
    END as error_rate
FROM warehouse.dim_time t
LEFT JOIN warehouse.fact_document_processing f ON t.id = f.time_id
GROUP BY t.date_value, t.day_name
ORDER BY t.date_value DESC;

-- View: Quality trends
CREATE OR REPLACE VIEW analytics.quality_trends AS
SELECT
    date_trunc('week', valid_from) as week,
    AVG(quality_score) as avg_quality,
    MIN(quality_score) as min_quality,
    COUNT(*) as document_count
FROM warehouse.dim_document
WHERE valid_from > NOW() - INTERVAL '90 days'
GROUP BY date_trunc('week', valid_from)
ORDER BY week DESC;

-- View: Top performing documents
CREATE OR REPLACE VIEW analytics.top_documents AS
SELECT
    d.id,
    d.title,
    d.quality_score,
    d.word_count,
    COALESCE(q.query_count, 0) as rag_queries,
    COALESCE(q.avg_relevance, 0) as avg_relevance
FROM warehouse.dim_document d
LEFT JOIN (
    SELECT document_id, COUNT(*) as query_count, AVG(retrieval_score) as avg_relevance
    FROM warehouse.fact_rag_queries
    GROUP BY document_id
) q ON d.id = q.document_id
WHERE d.is_active = true
ORDER BY COALESCE(q.query_count, 0) DESC, d.quality_score DESC
LIMIT 50;

-- ============================================================
-- RAG VIEWS
-- ============================================================

-- View: Chunk distribution by document
CREATE OR REPLACE VIEW rag.chunk_distribution AS
SELECT
    d.id,
    d.title,
    COUNT(c.id) as chunk_count,
    AVG(LENGTH(c.chunk_text)) as avg_chunk_size
FROM transform.documents d
JOIN rag.document_chunks c ON d.id = c.document_id
GROUP BY d.id, d.title;

-- View: Recent queries for monitoring
CREATE OR REPLACE VIEW rag.recent_queries AS
SELECT
    id,
    LEFT(query_text, 100) as query_preview,
    top_k,
    latency_ms,
    created_at
FROM rag.query_history
ORDER BY created_at DESC
LIMIT 100;

-- View: Vector store health
CREATE OR REPLACE VIEW rag.vector_health AS
SELECT
    v.model_name,
    COUNT(*) as total_vectors,
    COUNT(CASE WHEN v.is_active THEN 1 END) as active_vectors,
    MIN(v.indexed_at) as oldest_vector,
    MAX(v.indexed_at) as newest_vector
FROM rag.vector_store v
GROUP BY v.model_name;

-- ============================================================
-- MATERIALIZED VIEWS FOR PERFORMANCE
-- ============================================================

-- Materialized View: Document search index (refreshed on data changes)
CREATE MATERIALIZED VIEW IF NOT EXISTS rag.document_search_idx AS
SELECT
    c.id as chunk_id,
    d.id as document_id,
    d.title,
    d.file_type,
    d.language,
    c.chunk_text,
    c.embedding
FROM rag.document_chunks c
JOIN transform.documents d ON c.document_id = d.id
WHERE d.transform_status = 'completed';

-- Index on the materialized view for fast search
CREATE INDEX IF NOT EXISTS idx_doc_search_embedding
ON rag.document_search_idx USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- ============================================================
-- REPORTING FUNCTIONS
-- ============================================================

-- Function: Generate pipeline health report
CREATE OR REPLACE FUNCTION analytics.pipeline_health_report()
RETURNS TABLE (
    stage VARCHAR(50),
    metric VARCHAR(100),
    value BIGINT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 'staging' as stage, 'total_documents' as metric, COUNT(*)::BIGINT FROM staging.documents;
    RETURN QUERY
    SELECT 'staging', 'pending', COUNT(*)::BIGINT FROM staging.documents WHERE status = 'pending';
    RETURN QUERY
    SELECT 'staging', 'validated', COUNT(*)::BIGINT FROM staging.documents WHERE status = 'validated';
    RETURN QUERY
    SELECT 'staging', 'error', COUNT(*)::BIGINT FROM staging.documents WHERE status = 'error';

    RETURN QUERY
    SELECT 'transform', 'total', COUNT(*)::BIGINT FROM transform.documents;
    RETURN QUERY
    SELECT 'transform', 'high_quality', COUNT(*)::BIGINT FROM transform.documents WHERE quality_score >= 75;
    RETURN QUERY
    SELECT 'transform', 'low_quality', COUNT(*)::BIGINT FROM transform.documents WHERE quality_score < 50;

    RETURN QUERY
    SELECT 'warehouse', 'active_documents', COUNT(*)::BIGINT FROM warehouse.dim_document WHERE is_active = true;
    RETURN QUERY
    SELECT 'warehouse', 'total_queries', COUNT(*)::BIGINT FROM warehouse.fact_rag_queries;

    RETURN QUERY
    SELECT 'rag', 'total_chunks', COUNT(*)::BIGINT FROM rag.document_chunks;
    RETURN QUERY
    SELECT 'rag', 'total_vectors', COUNT(*)::BIGINT FROM rag.vector_store;
END;
$$ LANGUAGE plpgsql;

-- Function: Get data freshness metrics
CREATE OR REPLACE FUNCTION analytics.data_freshness()
RETURNS TABLE (
    layer VARCHAR(50),
    table_name VARCHAR(100),
    last_update TIMESTAMP,
    freshness_hours INTEGER
) AS $$
BEGIN
    RETURN QUERY
    SELECT 'staging'::VARCHAR, 'documents'::VARCHAR,
        MAX(ingested_at), EXTRACT(EPOCH FROM (NOW() - MAX(ingested_at)))/3600::INTEGER
    FROM staging.documents;

    RETURN QUERY
    SELECT 'transform'::VARCHAR, 'documents'::VARCHAR,
        MAX(extracted_at), EXTRACT(EPOCH FROM (NOW() - MAX(extracted_at)))/3600::INTEGER
    FROM transform.documents;

    RETURN QUERY
    SELECT 'warehouse'::VARCHAR, 'dim_document'::VARCHAR,
        MAX(valid_from), EXTRACT(EPOCH FROM (NOW() - MAX(valid_from)))/3600::INTEGER
    FROM warehouse.dim_document;

    RETURN QUERY
    SELECT 'rag'::VARCHAR, 'document_chunks'::VARCHAR,
        MAX(created_at), EXTRACT(EPOCH FROM (NOW() - MAX(created_at)))/3600::INTEGER
    FROM rag.document_chunks;
END;
$$ LANGUAGE plpgsql;