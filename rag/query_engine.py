"""
Query Engine
=============
RAG query processing with retrieval and generation.
Uses NVIDIA NIM for LLM inference with retrieved context.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional, list
import logging
import psycopg2
import requests

from .vector_store import VectorStore, SearchResult, SearchResults
from .embedding_generator import EmbeddingGenerator, NVIDIAEmbeddings

logger = logging.getLogger(__name__)


@dataclass
class RAGQueryResult:
    """Result of a RAG query with answer and sources."""
    query: str
    answer: str
    sources: list[SearchResult]
    retrieved_chunks: int
    generation_latency_ms: float
    total_latency_ms: float
    model: str
    token_count: int


class QueryEngine:
    """
    RAG Query Engine that combines retrieval and generation.
    """

    def __init__(
        self,
        database_url: str,
        api_key: Optional[str] = None,
        llm_model: str = "nvidia/llama-3.1-nemotron-70b-instruct"
    ):
        self.database_url = database_url
        self.api_key = api_key or os.getenv('NVIDIA_API_KEY')
        self.llm_model = llm_model

        self.vector_store = VectorStore(database_url)
        self.embedding_generator = EmbeddingGenerator(
            model=NVIDIAEmbeddings(api_key=self.api_key) if self.api_key else None
        )

    def query(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        use_rerank: bool = True
    ) -> RAGQueryResult:
        """
        Process a RAG query with retrieval and generation.

        Args:
            question: User's question
            top_k: Number of chunks to retrieve
            temperature: LLM temperature (0 = deterministic)
            max_tokens: Maximum tokens in response
            use_rerank: Whether to use reranking
        """
        start_time = time.time()

        # Generate query embedding
        query_embedding = self.embedding_generator.embed_text(question)
        retrieval_start = time.time()

        # Retrieve relevant chunks
        if use_rerank:
            search_results = self.vector_store.search_with_rerank(
                query_embedding,
                question,
                top_k=top_k,
                rerank_top_k=top_k
            )
        else:
            search_results = self.vector_store.search(
                query_embedding,
                top_k=top_k
            )

        retrieval_time = (time.time() - retrieval_start) * 1000

        # Build context from retrieved chunks
        context_chunks = []
        for result in search_results.results:
            context_chunks.append(f"[Source {result.rank}]: {result.chunk_text}")

        context = "\n\n".join(context_chunks)

        # Generate answer
        generation_start = time.time()
        answer, token_count = self._generate_answer(
            question=question,
            context=context,
            temperature=temperature,
            max_tokens=max_tokens
        )
        generation_time = (time.time() - generation_start) * 1000

        total_time = (time.time() - start_time) * 1000

        return RAGQueryResult(
            query=question,
            answer=answer,
            sources=search_results.results,
            retrieved_chunks=len(search_results.results),
            generation_latency_ms=generation_time,
            total_latency_ms=total_time,
            model=self.llm_model,
            token_count=token_count
        )

    def _generate_answer(
        self,
        question: str,
        context: str,
        temperature: float,
        max_tokens: int
    ) -> tuple[str, int]:
        """Generate answer using NVIDIA NIM API."""
        if not self.api_key:
            return self._mock_generate(question, context)

        try:
            response = requests.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.llm_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful AI assistant. Answer questions based only "
                                "on the provided context. If the context doesn't contain "
                                "relevant information, say so. Be concise and accurate."
                            )
                        },
                        {
                            "role": "user",
                            "content": f"Context:\n{context}\n\nQuestion: {question}"
                        }
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False
                },
                timeout=120
            )

            response.raise_for_status()
            data = response.json()

            content = data['choices'][0]['message']['content']
            tokens = data.get('usage', {}).get('total_tokens', 0)

            return content, tokens

        except requests.exceptions.RequestException as e:
            logger.error(f"Generation request failed: {e}")
            return self._mock_generate(question, context)

    def _mock_generate(self, question: str, context: str) -> tuple[str, int]:
        """Mock generation for testing without API."""
        # Simple extractive mock that pulls from context
        chunks = context.split("[Source ")
        relevant_text = ""

        for chunk in chunks[1:]:
            if chunk:
                relevant_text += chunk.split("]:")[1][:200] + "... "

        answer = (
            f"Based on the retrieved context, here's what I found:\n\n"
            f"{relevant_text[:500]}\n\n"
            f"This answer was generated using mock mode (no API key configured)."
        )

        return answer, len(answer.split())


class StreamingQueryEngine(QueryEngine):
    """
    Streaming version of QueryEngine for real-time response.
    """

    def query_stream(self, question: str, top_k: int = 5):
        """
        Process query with streaming response.
        Yields chunks of the generated answer.
        """
        # Retrieve first (non-streaming)
        query_embedding = self.embedding_generator.embed_text(question)
        search_results = self.vector_store.search(query_embedding, top_k=top_k)

        context_chunks = []
        for result in search_results.results:
            context_chunks.append(f"[Source {result.rank}]: {result.chunk_text}")
        context = "\n\n".join(context_chunks)

        # Stream generation
        if not self.api_key:
            yield from self._mock_stream(question, context)
            return

        try:
            response = requests.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.llm_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Answer based on context. Be concise."
                        },
                        {
                            "role": "user",
                            "content": f"Context:\n{context}\n\nQuestion: {question}"
                        }
                    ],
                    "temperature": 0.3,
                    "max_tokens": 1024,
                    "stream": True
                },
                stream=True,
                timeout=120
            )

            for line in response.iter_lines():
                if line:
                    data = line.decode('utf-8')
                    if data.startswith('data: '):
                        if data == 'data: [DONE]':
                            break
                        # Parse SSE data
                        import json
                        chunk_data = json.loads(data[6:])
                        content = chunk_data.get('choices', [{}])[0].get('delta', {}).get('content', '')
                        if content:
                            yield content

        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield from self._mock_stream(question, context)

    def _mock_stream(self, question: str, context: str):
        """Mock streaming response."""
        words = ["Based", "on", "the", "context", "provided,", "here's", "an", "answer."]
        for word in words:
            yield word + " "
        return


class QueryHistoryManager:
    """
    Manages query history for analytics and improvement.
    """

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _get_connection(self):
        return psycopg2.connect(self.database_url)

    def log_query(self, query_result: RAGQueryResult):
        """Log a query result to database."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                # Store query in rag.query_history
                cur.execute("""
                    INSERT INTO rag.query_history
                    (query_text, top_k, results, response_text, latency_ms, created_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                """, (
                    query_result.query,
                    query_result.retrieved_chunks,
                    query_result.sources[0].chunk_id if query_result.sources else None,
                    query_result.answer,
                    query_result.total_latency_ms
                ))

                # Also log to warehouse for analytics
                if query_result.sources:
                    source = query_result.sources[0]
                    cur.execute("""
                        INSERT INTO warehouse.fact_rag_queries
                        (query_text, document_id, response_text, retrieval_score, latency_ms, created_at)
                        VALUES (%s, %s, %s, %s, %s, NOW())
                    """, (
                        query_result.query,
                        source.document_id,
                        query_result.answer,
                        source.similarity,
                        query_result.total_latency_ms
                    ))

            conn.commit()

        finally:
            conn.close()

    def get_recent_queries(self, limit: int = 100) -> list[dict]:
        """Get recent query history."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, query_text, latency_ms, created_at,
                           LEFT(response_text, 100) as answer_preview
                    FROM rag.query_history
                    ORDER BY created_at DESC
                    LIMIT %s
                """, (limit,))

                columns = ['id', 'query_text', 'latency_ms', 'created_at', 'answer_preview']
                return [dict(zip(columns, row)) for row in cur.fetchall()]

        finally:
            conn.close()

    def get_query_stats(self) -> dict:
        """Get query statistics."""
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                stats = {}

                # Total queries
                cur.execute("SELECT COUNT(*) FROM rag.query_history")
                stats['total_queries'] = cur.fetchone()[0]

                # Average latency
                cur.execute("SELECT AVG(latency_ms) FROM rag.query_history")
                stats['avg_latency_ms'] = round(cur.fetchone()[0] or 0, 2)

                # Queries today
                cur.execute("""
                    SELECT COUNT(*) FROM rag.query_history
                    WHERE created_at > CURRENT_DATE
                """)
                stats['queries_today'] = cur.fetchone()[0]

                return stats

        finally:
            conn.close()


# Utility for building prompts
def build_rag_prompt(question: str, context: str, system_prompt: Optional[str] = None) -> list[dict]:
    """
    Build a RAG prompt from question and context.
    Returns messages for chat API.
    """
    system = system_prompt or (
        "You are a helpful AI assistant. Use the provided context to answer the user's question. "
        "If the answer is not in the context, say you don't know. Cite your sources."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]


# CLI test
if __name__ == "__main__":
    db_url = os.getenv(
        'DATABASE_URL',
        'postgresql://warehouse_user:warehouse_pass@localhost:5432/rag_warehouse'
    )

    api_key = os.getenv('NVIDIA_API_KEY')

    print("RAG Query Engine Test")
    print("=" * 50)

    engine = QueryEngine(db_url, api_key)

    # Test query
    question = "What are the main topics in the documents?"
    print(f"\nQuestion: {question}")

    result = engine.query(question, top_k=3)

    print(f"\nAnswer: {result.answer[:200]}...")
    print(f"Retrieval time: {result.generation_latency_ms:.0f}ms")
    print(f"Total time: {result.total_latency_ms:.0f}ms")
    print(f"Sources: {len(result.sources)}")