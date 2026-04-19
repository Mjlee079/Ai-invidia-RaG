"""
ETL/ELT Pipeline Engine
=======================
Orchestrates data extraction, transformation, and loading for the RAG Data Warehouse.
Uses a task-based architecture with dependency resolution and error handling.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import psycopg2
import logging
from concurrent.futures import ThreadPoolExecutor, Future
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    RETRY = "retry"


@dataclass
class PipelineTask:
    """Represents a single ETL task with its configuration."""
    task_id: str
    name: str
    extract_fn: Optional[Callable] = None
    transform_fn: Optional[Callable] = None
    load_fn: Optional[Callable] = None
    depends_on: list[str] = field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 3
    timeout_seconds: int = 300
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None


@dataclass
class PipelineConfig:
    """Configuration for the ETL pipeline."""
    database_url: str
    batch_size: int = 100
    parallel_workers: int = 4
    enable_monitoring: bool = True
    checkpoint_enabled: bool = True


class ETLDatabase:
    """Database connection handler for ETL operations."""

    def __init__(self, database_url: str):
        self.database_url = database_url

    def connect(self):
        """Establish database connection."""
        return psycopg2.connect(self.database_url)

    def execute_function(self, func_name: str, *args):
        """Execute a PostgreSQL function."""
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute(f"SELECT {func_name}(%s)", (','.join(str(a) for a in args),))
                result = cur.fetchone()
                conn.commit()
                return result[0] if result else None
        finally:
            conn.close()

    def get_pending_documents(self, limit: int = 100) -> list[dict]:
        """Fetch pending documents from staging."""
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, source_file, file_type, raw_content, metadata
                    FROM staging.documents
                    WHERE status = 'pending'
                    ORDER BY ingested_at
                    LIMIT %s
                """, (limit,))
                columns = ['id', 'source_file', 'file_type', 'raw_content', 'metadata']
                return [dict(zip(columns, row)) for row in cur.fetchall()]
        finally:
            conn.close()


class PipelineScheduler:
    """Schedules and executes ETL tasks with dependency resolution."""

    def __init__(self, config: PipelineConfig, db: ETLDatabase):
        self.config = config
        self.db = db
        self.tasks: dict[str, PipelineTask] = {}
        self.executor = ThreadPoolExecutor(max_workers=config.parallel_workers)

    def register_task(self, task: PipelineTask):
        """Register a task in the pipeline."""
        self.tasks[task.task_id] = task
        logger.info(f"Registered task: {task.name} ({task.task_id})")

    def get_executable_tasks(self) -> list[PipelineTask]:
        """Return tasks ready to execute (dependencies met)."""
        executable = []
        for task in self.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            # Check if all dependencies are successful
            deps_met = all(
                self.tasks[dep_id].status == TaskStatus.SUCCESS
                for dep_id in task.depends_on
            )
            if deps_met:
                executable.append(task)
        return executable

    def execute_task(self, task: PipelineTask) -> Future:
        """Execute a single task asynchronously."""
        task.status = TaskStatus.RUNNING
        logger.info(f"Executing task: {task.name}")

        def run():
            try:
                start_time = time.time()

                # Execute extract phase
                if task.extract_fn:
                    extracted = task.extract_fn(task)
                    task.result = extracted

                # Execute transform phase
                if task.transform_fn:
                    transformed = task.transform_fn(task)
                    task.result = transformed

                # Execute load phase
                if task.load_fn:
                    loaded = task.load_fn(task)
                    task.result = loaded

                elapsed = time.time() - start_time
                task.status = TaskStatus.SUCCESS
                task.error = None
                logger.info(f"Task {task.name} completed in {elapsed:.2f}s")

            except Exception as e:
                task.error = str(e)
                task.status = TaskStatus.FAILED
                logger.error(f"Task {task.name} failed: {e}")

            return task.result

        return self.executor.submit(run)

    def run(self, max_iterations: int = 100) -> dict[str, TaskStatus]:
        """
        Run the pipeline until all tasks complete or max iterations reached.
        Returns final status of all tasks.
        """
        iteration = 0
        futures: dict[str, Future] = {}

        while iteration < max_iterations:
            # Get tasks that can run
            executable = self.get_executable_tasks()

            if not executable and not futures:
                logger.info("No more tasks to execute")
                break

            # Submit executable tasks
            for task in executable:
                if task.task_id not in futures:
                    futures[task.task_id] = self.execute_task(task)

            # Wait for some futures to complete
            completed = []
            for task_id, future in futures.items():
                if future.done():
                    completed.append(task_id)

            # Clean up completed futures
            for task_id in completed:
                futures[task_id].result()  # Raise any exceptions
                del futures[task_id]

            iteration += 1

        return {task_id: self.tasks[task_id].status for task_id in self.tasks}


class DocumentETL:
    """
    Document ETL Pipeline
    Handles the complete flow: staging -> transform -> warehouse -> RAG
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.db = ETLDatabase(config.database_url)
        self.scheduler = PipelineScheduler(config, self.db)
        self._setup_tasks()

    def _setup_tasks(self):
        """Define the ETL pipeline tasks."""

        # Task 1: Validate documents in staging
        validate_task = PipelineTask(
            task_id="validate_staging",
            name="Validate Staging Documents",
            extract_fn=self._extract_for_validation,
            transform_fn=None,
            load_fn=self._load_validation_results,
            depends_on=[]
        )
        self.scheduler.register_task(validate_task)

        # Task 2: Clean and transform documents
        transform_task = PipelineTask(
            task_id="transform_documents",
            name="Transform Documents",
            extract_fn=self._extract_for_transform,
            transform_fn=self._clean_content,
            load_fn=self._load_transformed_document,
            depends_on=["validate_staging"]
        )
        self.scheduler.register_task(transform_task)

        # Task 3: Load to warehouse dimension
        warehouse_task = PipelineTask(
            task_id="load_warehouse",
            name="Load to Warehouse",
            extract_fn=self._extract_for_warehouse,
            transform_fn=None,
            load_fn=self._load_warehouse,
            depends_on=["transform_documents"]
        )
        self.scheduler.register_task(warehouse_task)

        # Task 4: Create document chunks for RAG
        chunk_task = PipelineTask(
            task_id="create_chunks",
            name="Create Document Chunks",
            extract_fn=self._extract_for_chunking,
            transform_fn=self._chunk_document,
            load_fn=self._load_chunks,
            depends_on=["load_warehouse"]
        )
        self.scheduler.register_task(chunk_task)

    def _extract_for_validation(self, task: PipelineTask) -> list[dict]:
        """Extract documents pending validation."""
        return self.db.get_pending_documents(limit=self.config.batch_size)

    def _load_validation_results(self, task: PipelineTask) -> dict:
        """Load validation results to staging."""
        results = []
        for doc in task.result or []:
            conn = self.db.connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT etl.validate_staged_document(%s)",
                        (doc['id'],)
                    )
                    validated = cur.fetchone()[0]
                    results.append({'id': doc['id'], 'validated': validated})
                conn.commit()
            finally:
                conn.close()
        return {'validated': len([r for r in results if r['validated']]), 'failed': len([r for r in results if not r['validated']])}

    def _extract_for_transform(self, task: PipelineTask) -> list[dict]:
        """Extract validated documents for transformation."""
        conn = self.db.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, source_file, file_type, raw_content
                    FROM staging.documents
                    WHERE status = 'validated'
                    ORDER BY ingested_at
                    LIMIT %s
                """, (self.config.batch_size,))
                columns = ['id', 'source_file', 'file_type', 'raw_content']
                return [dict(zip(columns, row)) for row in cur.fetchall()]
        finally:
            conn.close()

    def _clean_content(self, task: PipelineTask) -> list[dict]:
        """Clean and normalize document content."""
        cleaned = []
        for doc in task.result or []:
            content = doc.get('raw_content', '')
            # Remove multiple whitespace
            cleaned_content = ' '.join(content.split())
            # Remove control characters
            import re
            cleaned_content = re.sub(r'[\x00-\x09\x0B\x0C\x0E-\x1F\x7F]', '', cleaned_content)
            doc['cleaned_content'] = cleaned_content
            doc['char_count'] = len(cleaned_content)
            doc['word_count'] = len(cleaned_content.split())
            cleaned.append(doc)
        return cleaned

    def _load_transformed_document(self, task: PipelineTask) -> dict:
        """Load transformed documents to transform layer."""
        results = []
        for doc in task.result or []:
            conn = self.db.connect()
            try:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT etl.transform_document(%s)
                    """, (doc['id'],))
                    transform_id = cur.fetchone()[0]
                    results.append({'staging_id': doc['id'], 'transform_id': transform_id})
                conn.commit()
            finally:
                conn.close()
        return {'transformed': len(results)}

    def _extract_for_warehouse(self, task: PipelineTask) -> list[dict]:
        """Extract completed transforms for warehouse load."""
        conn = self.db.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id FROM transform.documents
                    WHERE transform_status = 'completed'
                    ORDER BY extracted_at
                    LIMIT %s
                """, (self.config.batch_size,))
                return [{'transform_id': row[0]} for row in cur.fetchall()]
        finally:
            conn.close()

    def _load_warehouse(self, task: PipelineTask) -> dict:
        """Load documents to warehouse dimensions."""
        results = []
        for doc in task.result or []:
            conn = self.db.connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT warehouse.load_dim_document(%s)",
                        (doc['transform_id'],)
                    )
                conn.commit()
                results.append({'transform_id': doc['transform_id'], 'loaded': True})
            except Exception as e:
                logger.error(f"Failed to load to warehouse: {e}")
                results.append({'transform_id': doc['transform_id'], 'loaded': False, 'error': str(e)})
            finally:
                conn.close()
        return {'loaded': len([r for r in results if r.get('loaded')]), 'failed': len([r for r in results if not r.get('loaded')])}

    def _extract_for_chunking(self, task: PipelineTask) -> list[dict]:
        """Extract documents ready for chunking."""
        conn = self.db.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, cleaned_content, title
                    FROM transform.documents
                    WHERE transform_status = 'completed'
                    AND char_count > 0
                    LIMIT %s
                """, (self.config.batch_size,))
                columns = ['id', 'cleaned_content', 'title']
                return [dict(zip(columns, row)) for row in cur.fetchall()]
        finally:
            conn.close()

    def _chunk_document(self, task: PipelineTask) -> list[dict]:
        """Split documents into chunks for RAG."""
        chunks = []
        chunk_size = 1000  # characters
        overlap = 200  # overlap between chunks

        for doc in task.result or []:
            content = doc.get('cleaned_content', '')
            title = doc.get('title', '')
            doc_id = doc['id']

            start = 0
            chunk_index = 0
            while start < len(content):
                end = min(start + chunk_size, len(content))
                chunk_text = content[start:end]

                chunks.append({
                    'document_id': doc_id,
                    'chunk_index': chunk_index,
                    'chunk_text': chunk_text,
                    'char_start': start,
                    'char_end': end
                })

                chunk_index += 1
                start = end - overlap if end < len(content) else end

        return chunks

    def _load_chunks(self, task: PipelineTask) -> dict:
        """Load chunks to RAG schema."""
        results = []
        for chunk in task.result or []:
            conn = self.db.connect()
            try:
                with conn.cursor() as cur:
                    cur.execute("""
                        INSERT INTO rag.document_chunks
                        (document_id, chunk_index, chunk_text, char_start, char_end)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING id
                    """, (
                        chunk['document_id'],
                        chunk['chunk_index'],
                        chunk['chunk_text'],
                        chunk['char_start'],
                        chunk['char_end']
                    ))
                    chunk_id = cur.fetchone()[0]
                conn.commit()
                results.append({'chunk_id': str(chunk_id), 'loaded': True})
            except Exception as e:
                logger.error(f"Failed to load chunk: {e}")
                results.append({'loaded': False, 'error': str(e)})
            finally:
                conn.close()

        return {'chunks_created': len(results)}

    def run_full_pipeline(self) -> dict[str, TaskStatus]:
        """Execute the complete ETL pipeline."""
        logger.info("Starting full document ETL pipeline")
        return self.scheduler.run()


class IncrementalETL(DocumentETL):
    """
    Incremental ETL that processes only new documents since last checkpoint.
    """

    def __init__(self, config: PipelineConfig, checkpoint_id: Optional[str] = None):
        super().__init__(config)
        self.checkpoint_id = checkpoint_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    def _get_checkpoint(self) -> datetime:
        """Get last successful run timestamp."""
        conn = self.db.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT MAX(checked_at) FROM staging.data_quality_log
                    WHERE check_type = 'pipeline_checkpoint'
                    AND passed = true
                """)
                result = cur.fetchone()[0]
                return result if result else datetime.min
        finally:
            conn.close()

    def run_incremental(self) -> dict[str, Any]:
        """Run incremental pipeline from checkpoint."""
        last_run = self._get_checkpoint()
        logger.info(f"Running incremental ETL since {last_run}")

        conn = self.db.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, source_file, file_type, raw_content
                    FROM staging.documents
                    WHERE ingested_at > %s
                    AND status = 'pending'
                    ORDER BY ingested_at
                    LIMIT %s
                """, (last_run, self.config.batch_size))
                columns = ['id', 'source_file', 'file_type', 'raw_content']
                documents = [dict(zip(columns, row)) for row in cur.fetchall()]
        finally:
            conn.close()

        processed = 0
        failed = 0

        for doc in documents:
            try:
                # Validate
                self.db.execute_function('etl.validate_staged_document', str(doc['id']))
                # Transform
                self.db.execute_function('etl.transform_document', str(doc['id']))
                processed += 1
            except Exception as e:
                logger.error(f"Failed to process document {doc['id']}: {e}")
                failed += 1

        # Record checkpoint
        self._record_checkpoint(processed, failed)

        return {'processed': processed, 'failed': failed, 'checkpoint': self.checkpoint_id}

    def _record_checkpoint(self, processed: int, failed: int):
        """Record successful pipeline completion."""
        conn = self.db.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO staging.data_quality_log
                    (table_name, check_type, check_value, passed, error_message)
                    VALUES (%s, %s, %s, %s, %s)
                """, (
                    'pipeline',
                    'pipeline_checkpoint',
                    f'{{"processed": {processed}, "failed": {failed}, "checkpoint": "{self.checkpoint_id}"}}',
                    True,
                    None
                ))
            conn.commit()
        finally:
            conn.close()


# Configuration factory
def create_pipeline_config(database_url: str, **kwargs) -> PipelineConfig:
    """Create pipeline configuration from environment/database URL."""
    return PipelineConfig(
        database_url=database_url,
        batch_size=kwargs.get('batch_size', 100),
        parallel_workers=kwargs.get('parallel_workers', 4),
        enable_monitoring=kwargs.get('enable_monitoring', True),
        checkpoint_enabled=kwargs.get('checkpoint_enabled', True)
    )


# CLI entry point
if __name__ == "__main__":
    import os

    db_url = os.getenv('DATABASE_URL', 'postgresql://warehouse_user:warehouse_pass@localhost:5432/rag_warehouse')
    config = create_pipeline_config(db_url)

    print("Starting ETL Pipeline...")

    # Run full pipeline
    etl = DocumentETL(config)
    results = etl.run_full_pipeline()

    print("\nPipeline Results:")
    for task_id, status in results.items():
        print(f"  {task_id}: {status.value}")