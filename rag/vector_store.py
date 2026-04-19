"""
Vector Store
=============
pgvector-based vector store for semantic search in RAG system.
Provides efficient similarity search with filtering and ranking.
"""

import logging
from dataclasses import dataclass
from typing import Optional, list
import psycopg2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Single search result with metadata."""
    chunk_id: str
    document_id: str
    chunk_text: str
    title: str
    similarity: float
    rank: int


@dataclass
class SearchResults:
    """Collection of search results."""
    query: str
    results: list[SearchResult]
    total_results: int
    search_time_ms: float
   召回率: Optional[float] = None  # Recall metric if applicable


class VectorStore:
    """
    PostgreSQL/pgvector-based vector store for document retrieval.
    """

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _get_connection(self):
        """Get database connection."""
        return psycopg2.connect(self.database_url)

    def create_tables(self):
        """Create necessary tables for vector storage."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                # Enable pgvector extension
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

                # Create document chunks table with vector column
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS rag.document_chunks (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        document_id UUID,
                        chunk_index INTEGER,
                        chunk_text TEXT NOT NULL,
                        embedding VECTOR(1536),
                        char_start INTEGER,
                        char_end INTEGER,
                        created_at TIMESTAMP DEFAULT NOW()
                    )
                """)

                # Create index for vector search
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding
                    ON rag.document_chunks
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                """)

                # Create metadata table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS rag.vector_store (
                        id SERIAL PRIMARY KEY,
                        chunk_id UUID REFERENCES rag.document_chunks(id),
                        model_name VARCHAR(100),
                        embedding_dimension INTEGER,
                        indexed_at TIMESTAMP DEFAULT NOW(),
                        is_active BOOLEAN DEFAULT true
                    )
                """)

            conn.commit()
            logger.info("Vector store tables created successfully")

        finally:
            conn.close()

    def insert_chunk(
        self,
        document_id: str,
        chunk_index: int,
        chunk_text: str,
        embedding: list[float],
        metadata: Optional[dict] = None
    ) -> str:
        """Insert a single chunk with its embedding."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                # Convert embedding to vector string format
                embedding_str = '[' + ','.join(map(str, embedding)) + ']'

                cur.execute("""
                    INSERT INTO rag.document_chunks
                    (document_id, chunk_index, chunk_text, embedding, char_start, char_end)
                    VALUES (%s, %s, %s, %s::vector, %s, %s)
                    RETURNING id
                """, (
                    document_id,
                    chunk_index,
                    chunk_text,
                    embedding_str,
                    0,  # char_start
                    len(chunk_text)  # char_end
                ))

                chunk_id = cur.fetchone()[0]

                # Record in vector_store metadata
                if metadata:
                    cur.execute("""
                        INSERT INTO rag.vector_store (chunk_id, model_name, embedding_dimension)
                        VALUES (%s, %s, %s)
                    """, (chunk_id, metadata.get('model', 'NV-Embed-QA'), len(embedding)))

            conn.commit()
            return str(chunk_id)

        finally:
            conn.close()

    def insert_chunks_batch(
        self,
        chunks: list[dict],
        model_name: str = "NV-Embed-QA"
    ) -> dict:
        """
        Batch insert chunks with embeddings.

        chunks format: [
            {
                'document_id': 'uuid',
                'chunk_index': 0,
                'chunk_text': 'text content',
                'embedding': [0.1, 0.2, ...]
            },
            ...
        ]
        """
        conn = self._get_connection()
        inserted = 0
        failed = 0

        try:
            with conn.cursor() as cur:
                for chunk in chunks:
                    try:
                        embedding_str = '[' + ','.join(map(str, chunk['embedding'])) + ']'

                        cur.execute("""
                            INSERT INTO rag.document_chunks
                            (document_id, chunk_index, chunk_text, embedding, char_start, char_end)
                            VALUES (%s, %s, %s, %s::vector, %s, %s)
                            RETURNING id
                        """, (
                            chunk['document_id'],
                            chunk['chunk_index'],
                            chunk['chunk_text'],
                            embedding_str,
                            chunk.get('char_start', 0),
                            chunk.get('char_end', len(chunk['chunk_text']))
                        ))

                        chunk_id = cur.fetchone()[0]

                        # Metadata
                        cur.execute("""
                            INSERT INTO rag.vector_store (chunk_id, model_name, embedding_dimension)
                            VALUES (%s, %s, %s)
                        """, (chunk_id, model_name, len(chunk['embedding'])))

                        inserted += 1

                    except Exception as e:
                        logger.error(f"Failed to insert chunk: {e}")
                        failed += 1

            conn.commit()

        finally:
            conn.close()

        return {'inserted': inserted, 'failed': failed}

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: Optional[dict] = None,
        document_ids: Optional[list[str]] = None
    ) -> SearchResults:
        """
        Search for similar chunks using vector similarity.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filters: Optional metadata filters
            document_ids: Optional list to limit search to specific documents
        """
        import time
        start_time = time.time()

        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                # Build query with optional filters
                query_embedding_str = '[' + ','.join(map(str, query_embedding)) + ']'

                # Base query using vector similarity
                sql = """
                    SELECT
                        c.id as chunk_id,
                        c.document_id,
                        c.chunk_text,
                        d.title,
                        1 - (c.embedding <=> %s::vector) as similarity
                    FROM rag.document_chunks c
                    JOIN transform.documents d ON c.document_id = d.id
                    WHERE c.embedding IS NOT NULL
                """

                params = [query_embedding_str]

                # Add document filter
                if document_ids:
                    placeholders = ','.join(['%s'] * len(document_ids))
                    sql += f" AND c.document_id IN ({placeholders})"
                    params.extend(document_ids)

                # Add metadata filters
                if filters:
                    for key, value in filters.items():
                        sql += f" AND c.metadata->>'{key}' = %s"
                        params.append(str(value))

                # Order by similarity and limit
                sql += """
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                """
                params.append(query_embedding_str)
                params.append(top_k)

                cur.execute(sql, params)
                rows = cur.fetchall()

                results = []
                for rank, row in enumerate(rows, 1):
                    results.append(SearchResult(
                        chunk_id=str(row[0]),
                        document_id=str(row[1]),
                        chunk_text=row[2],
                        title=row[3] or 'Untitled',
                        similarity=float(row[4]),
                        rank=rank
                    ))

                search_time = (time.time() - start_time) * 1000

                return SearchResults(
                    query="",  # Query not stored in this method
                    results=results,
                    total_results=len(results),
                    search_time_ms=search_time
                )

        finally:
            conn.close()

    def search_with_rerank(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 10,
        rerank_top_k: int = 5
    ) -> SearchResults:
        """
        Search with optional reranking based on keyword overlap.
        """
        # Initial vector search
        initial_results = self.search(query_embedding, top_k=top_k * 2)

        if not initial_results.results:
            return initial_results

        # Simple reranking based on keyword overlap
        query_words = set(query_text.lower().split())

        def rerank_score(result: SearchResult) -> float:
            # Combine vector similarity with keyword overlap
            text_words = set(result.chunk_text.lower().split())
            overlap = len(query_words & text_words) / max(len(query_words), 1)
            return result.similarity * 0.7 + overlap * 0.3

        # Rerank and limit
        reranked = sorted(initial_results.results, key=rerank_score, reverse=True)[:rerank_top_k]

        # Update ranks
        for i, result in enumerate(reranked):
            result.rank = i + 1

        return SearchResults(
            query=query_text,
            results=reranked,
            total_results=len(reranked),
            search_time_ms=initial_results.search_time_ms
        )

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        """Retrieve a specific chunk by ID."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        c.id, c.document_id, c.chunk_index, c.chunk_text,
                        c.char_start, c.char_end, c.created_at,
                        d.title, d.source_file
                    FROM rag.document_chunks c
                    JOIN transform.documents d ON c.document_id = d.id
                    WHERE c.id = %s
                """, (chunk_id,))

                row = cur.fetchone()
                if row:
                    return {
                        'id': str(row[0]),
                        'document_id': str(row[1]),
                        'chunk_index': row[2],
                        'chunk_text': row[3],
                        'char_start': row[4],
                        'char_end': row[5],
                        'created_at': row[6],
                        'title': row[7],
                        'source_file': row[8]
                    }
                return None

        finally:
            conn.close()

    def delete_document_chunks(self, document_id: str) -> int:
        """Delete all chunks for a document."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                # First delete from vector_store
                cur.execute("""
                    DELETE FROM rag.vector_store
                    WHERE chunk_id IN (SELECT id FROM rag.document_chunks WHERE document_id = %s)
                """, (document_id,))

                # Then delete chunks
                cur.execute("""
                    DELETE FROM rag.document_chunks
                    WHERE document_id = %s
                """, (document_id,))

                deleted = cur.rowcount

            conn.commit()
            return deleted

        finally:
            conn.close()

    def get_stats(self) -> dict:
        """Get vector store statistics."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                stats = {}

                # Total chunks
                cur.execute("SELECT COUNT(*) FROM rag.document_chunks")
                stats['total_chunks'] = cur.fetchone()[0]

                # Chunks with embeddings
                cur.execute("SELECT COUNT(*) FROM rag.document_chunks WHERE embedding IS NOT NULL")
                stats['indexed_chunks'] = cur.fetchone()[0]

                # Unique documents
                cur.execute("SELECT COUNT(DISTINCT document_id) FROM rag.document_chunks")
                stats['unique_documents'] = cur.fetchone()[0]

                # Model usage
                cur.execute("""
                    SELECT model_name, COUNT(*) as count
                    FROM rag.vector_store
                    GROUP BY model_name
                """)
                stats['model_usage'] = dict(cur.fetchall())

                return stats

        finally:
            conn.close()

    def index_health(self) -> dict:
        """Check index health and recommend rebuilds if needed."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                health = {}

                # Check approximate vector count
                cur.execute("""
                    SELECT reltuples::bigint AS estimate
                    FROM pg_class
                    WHERE relname = 'document_chunks'
                """)
                health['estimated_rows'] = cur.fetchone()[0]

                # Index size
                cur.execute("""
                    SELECT pg_size_pretty(pg_indexes_size('rag.document_chunks'))
                """)
                health['index_size'] = cur.fetchone()[0]

                # Last analyze
                cur.execute("""
                    SELECT last_analyze FROM pg_stat_user_tables
                    WHERE schemaname = 'rag' AND relname = 'document_chunks'
                """)
                health['last_analyze'] = cur.fetchone()[0]

                return health

        finally:
            conn.close()


# Utility functions
def normalize_vector(vector: list[float]) -> list[float]:
    """Normalize a vector to unit length."""
    import numpy as np
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return (np.array(vector) / norm).tolist()


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    import numpy as np
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


if __name__ == "__main__":
    import os

    db_url = os.getenv(
        'DATABASE_URL',
        'postgresql://warehouse_user:warehouse_pass@localhost:5432/rag_warehouse'
    )

    store = VectorStore(db_url)

    # Test insert and search
    print("Vector Store Test")
    print("=" * 50)

    # Get stats
    stats = store.get_stats()
    print(f"\nStats: {stats}")

    # Health check
    health = store.index_health()
    print(f"\nHealth: {health}")