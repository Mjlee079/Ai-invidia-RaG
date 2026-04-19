"""
Embedding Generator
====================
Generates embeddings using NVIDIA's embedding models via NVIDIA NIM API.
Supports multiple embedding models and batch processing.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional, list
import logging
from abc import ABC, abstractmethod

import requests
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    text: str
    embedding: list[float]
    model: str
    tokens: int
    latency_ms: float


@dataclass
class BatchEmbeddingResult:
    """Batch embedding results."""
    results: list[EmbeddingResult]
    total_tokens: int
    total_latency_ms: float
    failed_count: int


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""

    @abstractmethod
    def embed(self, text: str) -> EmbeddingResult:
        """Generate embedding for a single text."""
        pass

    @abstractmethod
    def embed_batch(self, texts: list[str], batch_size: int = 32) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts."""
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Return embedding dimension."""
        pass


class NVIDIAEmbeddings(EmbeddingModel):
    """
    NVIDIA NIM API embeddings implementation.
    Uses NVIDIA's embedding models for high-quality vector representations.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "NV-Embed-QA",
        base_url: str = "https://integrate.api.nvidia.com/v1"
    ):
        self.api_key = api_key or os.getenv('NVIDIA_API_KEY')
        self.model = model
        self.base_url = base_url

        if not self.api_key:
            logger.warning("No NVIDIA API key provided. Embedding generation will use mock data.")

    def _get_headers(self) -> dict:
        """Get request headers with API key."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def embed(self, text: str) -> EmbeddingResult:
        """Generate embedding for a single text."""
        start_time = time.time()

        if not self.api_key:
            return self._mock_embedding(text)

        try:
            response = requests.post(
                f"{self.base_url}/embeddings",
                headers=self._get_headers(),
                json={
                    "input": text,
                    "model": self.model,
                    "encoding_format": "float"
                },
                timeout=60
            )

            response.raise_for_status()
            data = response.json()

            return EmbeddingResult(
                text=text,
                embedding=data['data'][0]['embedding'],
                model=self.model,
                tokens=data.get('usage', {}).get('total_tokens', 0),
                latency_ms=(time.time() - start_time) * 1000
            )

        except requests.exceptions.RequestException as e:
            logger.error(f"Embedding request failed: {e}")
            # Fallback to mock on error
            return self._mock_embedding(text)

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts."""
        results = []
        total_tokens = 0
        total_latency = 0.0
        failed_count = 0

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            if not self.api_key:
                # Mock batch
                batch_results = [self._mock_embedding(text) for text in batch]
            else:
                batch_results = []
                try:
                    response = requests.post(
                        f"{self.base_url}/embeddings",
                        headers=self._get_headers(),
                        json={
                            "input": batch,
                            "model": self.model,
                            "encoding_format": "float"
                        },
                        timeout=120
                    )

                    response.raise_for_status()
                    data = response.json()

                    for j, item in enumerate(data['data']):
                        result = EmbeddingResult(
                            text=batch[j],
                            embedding=item['embedding'],
                            model=self.model,
                            tokens=1,  # Approximate
                            latency_ms=0
                        )
                        batch_results.append(result)

                except requests.exceptions.RequestException as e:
                    logger.error(f"Batch embedding failed: {e}")
                    # Fallback to mock for failed batch
                    batch_results = [self._mock_embedding(text) for text in batch]
                    failed_count += len(batch)

            results.extend(batch_results)

        # Calculate totals
        total_tokens = sum(r.tokens for r in results)
        total_latency = sum(r.latency_ms for r in results)

        return BatchEmbeddingResult(
            results=results,
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
            failed_count=failed_count
        )

    def _mock_embedding(self, text: str) -> EmbeddingResult:
        """Generate a mock embedding for testing without API key."""
        # Use text hash to generate deterministic fake embedding
        import hashlib

        # Create a deterministic seed from text
        text_hash = hashlib.sha256(text.encode()).digest()

        # Generate 1536-dim vector (NVIDIA Embed-QA dimension)
        np.random.seed(int.from_bytes(text_hash[:4], 'little') % (2**31))
        embedding = np.random.randn(1536).tolist()

        # Normalize
        norm = np.linalg.norm(embedding)
        embedding = (np.array(embedding) / norm).tolist()

        return EmbeddingResult(
            text=text,
            embedding=embedding,
            model=f"{self.model} (mock)",
            tokens=len(text.split()),
            latency_ms=5.0  # Mock latency
        )

    def get_dimension(self) -> int:
        """Return embedding dimension."""
        return 1536  # NVIDIA Embed-QA dimension


class EmbeddingGenerator:
    """
    High-level embedding generation with caching and optimization.
    """

    def __init__(self, model: Optional[EmbeddingModel] = None):
        self.model = model or NVIDIAEmbeddings()
        self._cache: dict[str, list[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0

    def embed_text(self, text: str, use_cache: bool = True) -> list[float]:
        """
        Embed a single text with optional caching.
        """
        # Check cache
        if use_cache and text in self._cache:
            self._cache_hits += 1
            return self._cache[text]

        self._cache_misses += 1

        # Generate embedding
        result = self.model.embed(text)

        # Cache result
        if use_cache:
            self._cache[text] = result.embedding

        return result.embedding

    def embed_chunks(self, chunks: list[str], batch_size: int = 32) -> list[list[float]]:
        """
        Embed multiple chunks with batching.
        """
        if not chunks:
            return []

        result = self.model.embed_batch(chunks, batch_size)

        # Cache all embeddings
        for r in result.results:
            self._cache[r.text] = r.embedding

        return [r.embedding for r in result.results]

    def get_cache_stats(self) -> dict:
        """Get cache performance statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0

        return {
            'cache_size': len(self._cache),
            'hits': self._cache_hits,
            'misses': self._cache_misses,
            'hit_rate': hit_rate
        }

    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("Embedding cache cleared")


class EmbeddingStore:
    """
    Stores and manages embeddings with database persistence.
    """

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _get_connection(self):
        import psycopg2
        return psycopg2.connect(self.database_url)

    def store_embeddings(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        model_name: str = "NV-Embed-QA"
    ) -> dict:
        """
        Store embeddings in the database.
        """
        if len(chunk_ids) != len(embeddings):
            raise ValueError("chunk_ids and embeddings must have same length")

        conn = self._get_connection()
        stored = 0
        failed = 0

        try:
            with conn.cursor() as cur:
                for chunk_id, embedding in zip(chunk_ids, embeddings):
                    try:
                        # Convert list to string format for PostgreSQL
                        embedding_str = '[' + ','.join(map(str, embedding)) + ']'

                        cur.execute("""
                            INSERT INTO rag.vector_store (chunk_id, model_name, embedding_dimension)
                            SELECT %s, %s, %s
                            WHERE NOT EXISTS (
                                SELECT 1 FROM rag.vector_store WHERE chunk_id = %s
                            )
                        """, (chunk_id, model_name, len(embedding), chunk_id))

                        # Update the chunk with embedding
                        cur.execute("""
                            UPDATE rag.document_chunks
                            SET embedding = %s::vector
                            WHERE id = %s
                        """, (embedding_str, chunk_id))

                        stored += 1

                    except Exception as e:
                        logger.error(f"Failed to store embedding for chunk {chunk_id}: {e}")
                        failed += 1

            conn.commit()

        finally:
            conn.close()

        return {'stored': stored, 'failed': failed}

    def get_embedding(self, chunk_id: str) -> Optional[list[float]]:
        """Retrieve a stored embedding."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT embedding FROM rag.document_chunks
                    WHERE id = %s
                """, (chunk_id,))

                result = cur.fetchone()
                if result and result[0]:
                    # Convert numpy array to list if needed
                    emb = result[0]
                    if hasattr(emb, 'tolist'):
                        return emb.tolist()
                    return list(emb)
                return None

        finally:
            conn.close()

    def count_embeddings(self) -> int:
        """Count total stored embeddings."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT COUNT(*) FROM rag.document_chunks
                    WHERE embedding IS NOT NULL
                """)
                return cur.fetchone()[0]

        finally:
            conn.close()


# CLI test
if __name__ == "__main__":
    import sys

    generator = EmbeddingGenerator()

    # Test single embedding
    if len(sys.argv) > 1:
        text = sys.argv[1]
        print(f"Embedding: {text[:50]}...")
        embedding = generator.embed_text(text)
        print(f"Dimension: {len(embedding)}")
        print(f"First 5 values: {embedding[:5]}")

    # Test batch
    texts = [
        "What is machine learning?",
        "How does neural network work?",
        "What is deep learning?"
    ]

    print("\nBatch embedding:")
    results = generator.embed_chunks(texts)
    for i, emb in enumerate(results):
        print(f"  Text {i}: dim={len(emb)}, vals={emb[:3]}")

    print(f"\nCache stats: {generator.get_cache_stats()}")