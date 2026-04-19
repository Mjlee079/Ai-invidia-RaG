# RAG AI Data Warehouse System

A production-ready RAG (Retrieval Augmented Generation) system with complete data warehouse infrastructure using PostgreSQL, Docker, Streamlit, and NVIDIA AI stack.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        NVIDIA AI Stack                              │
│  ┌─────────────┐  ┌────────────────────┐  ┌─────────────────────┐  │
│  │   NIM API   │  │  Embedding Models  │  │   LLM Models        │  │
│  │  (Inference)│  │  (NV-Embed-QA)     │  │  (Nemotron, Llama)  │  │
│  └─────────────┘  └────────────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    ETL/ELT Pipeline Layer                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │   Extract    │─▶│  Transform   │─▶│    Load      │              │
│  │  (Files/API) │  │ (Clean/Enrich)│  │ (Warehouse)  │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   PostgreSQL Data Warehouse                         │
│  ┌──────────┐  ┌────────────┐  ┌───────────┐  ┌─────────┐        │
│  │ staging  │  │  transform  │  │ warehouse │  │   rag   │        │
│  │ (Raw)    │  │ (Clean)     │  │ (Mart)    │  │ (Vector)│        │
│  └──────────┘  └────────────┘  └───────────┘  └─────────┘        │
│                        │                                           │
│                  ┌──────┴──────┐                                    │
│                  │  pgvector  │                                    │
│                  │  (Vectors) │                                    │
│                  └────────────┘                                    │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend                              │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐  │
│  │ Dashboard  │  │  Documents │  │ RAG Query  │  │  Analytics │  │
│  │  Monitor   │  │  Manage    │  │  Interface │  │  Reports   │  │
│  └────────────┘  └────────────┘  └────────────┘  └────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
/data-warehouse
├── docker-compose.yml      # Docker orchestration
├── Dockerfile              # Main Docker image
├── Dockerfile.etl          # ETL pipeline image
├── Dockerfile.streamlit    # Streamlit app image
├── requirements.etl.txt    # ETL dependencies
├── requirements.streamlit.txt # Streamlit dependencies
├── config/
│   └── config.yaml         # System configuration
├── sql/
│   ├── schemas.sql         # Database schemas (staging, transform, warehouse, analytics, rag)
│   ├── etl_functions.sql   # PostgreSQL ETL functions
│   └── views.sql            # Analytics views and materialized views
├── etl/
│   └── pipeline.py          # ETL pipeline orchestration
├── rag/
│   ├── document_processor.py  # Document parsing and chunking
│   ├── embedding_generator.py # NVIDIA embedding generation
│   ├── vector_store.py         # pgvector operations
│   └── query_engine.py         # RAG query processing
└── streamlit/
    └── app.py              # Streamlit dashboard and RAG UI
```

## Data Warehouse Schemas

### 1. STAGING Schema (Raw Ingestion)
```sql
-- Holds raw ingested data before processing
staging.documents       -- Raw file metadata and content
staging.source_systems  -- Source system tracking
staging.data_quality_log -- Pipeline execution logs
```

**Purpose**: Acts as the "landing zone" for ELT. Data arrives here first, gets validated, then moves downstream.

### 2. TRANSFORM Schema (Data Processing)
```sql
-- Cleaned and enriched data
transform.documents      -- Cleaned document content
transform.entities       -- Extracted entities (NER)
transform.quality_metrics -- Data quality measurements
```

**Purpose**: Where data cleaning, normalization, and enrichment happens. Quality scores are computed here.

### 3. WAREHOUSE Schema (Business Data)
```sql
-- SCD Type 2 dimensions and fact tables
warehouse.dim_document   -- Document dimension (slowly changing)
warehouse.dim_time       -- Date/time dimension
warehouse.dim_source     -- Source system dimension
warehouse.fact_document_processing -- Processing metrics
warehouse.fact_rag_queries -- RAG query history
```

**Purpose**: Business-ready data marts. Uses Kimball methodology with conformed dimensions.

### 4. ANALYTICS Schema (Reporting)
```sql
-- OLAP-ready aggregations
analytics.daily_processing_summary -- Daily metrics
analytics.query_performance -- Query latency percentiles
```

**Purpose**: Pre-computed aggregations for fast reporting.

### 5. RAG Schema (Vector Operations)
```sql
-- RAG-specific data
rag.document_chunks   -- Document chunks with embeddings (VECTOR)
rag.vector_store      -- Vector metadata and index tracking
rag.query_history     -- Query execution history
```

**Purpose**: Stores vector embeddings for semantic search using pgvector.

## ETL Pipeline Explained

### Pipeline Architecture (`etl/pipeline.py`)

```python
class PipelineTask:
    # Each task has: extract_fn, transform_fn, load_fn
    # Dependencies define execution order
    # Supports retry with exponential backoff
```

**Pipeline Flow:**
```
1. validate_staging  → Validates raw documents in staging
       ↓
2. transform_documents → Cleans content, computes quality
       ↓
3. load_warehouse    → Loads to dimension tables
       ↓
4. create_chunks      → Creates RAG-ready chunks
```

### PostgreSQL ETL Functions (`sql/etl_functions.sql`)

**Key Functions:**

1. **`etl.load_to_staging()`** - Ingests raw documents
```sql
-- Inserts into staging.documents with checksum
SELECT etl.load_to_staging('file.pdf', 'pdf', 1024, 'content...', '{}');
```

2. **`etl.validate_staged_document()`** - Validates content
```sql
-- Checks content exists and checksum matches
SELECT etl.validate_staged_document('uuid-here');
```

3. **`transform.compute_quality_score()`** - Scores 0-100
```sql
-- Based on length, word avg length, punctuation, uppercase
SELECT transform.compute_quality_score('Document content here...');
```

4. **`transform.clean_content()`** - Normalizes text
```sql
-- Removes control chars, normalizes whitespace
SELECT transform.clean_content(raw_text);
```

5. **`etl.run_document_pipeline()`** - Orchestrates full flow
```sql
-- Executes validate → transform → warehouse_load
SELECT etl.run_document_pipeline('staging-uuid');
```

## RAG System Explained

### Document Processing (`rag/document_processor.py`)

**Supported Formats:**
- `.txt` - Plain text
- `.csv` - CSV with headers
- `.json` - JSON documents
- `.pdf` - PDF (requires pdfplumber)
- `.html` - HTML (strips tags)

**Chunking Strategy:**
- Default: 1000 characters per chunk
- Overlap: 200 characters between chunks
- Respects sentence boundaries when possible

### Embedding Generation (`rag/embedding_generator.py`)

**Model**: NVIDIA NV-Embed-QA (1536 dimensions)

**Process:**
```python
# Single text embedding
embedding = generator.embed_text("What is AI?")

# Batch embedding (more efficient)
embeddings = generator.embed_chunks(["chunk1", "chunk2"], batch_size=32)
```

**Caching**: Results cached in memory to avoid re-computation.

### Vector Store (`rag/vector_store.py`)

**Backend**: pgvector (PostgreSQL extension)

**Index Type**: IVFFlat (Inverted File Index)
- Lists: 100 (balances speed vs accuracy)
- Metric: Cosine similarity

**Operations:**
```python
# Insert chunks with embeddings
store.insert_chunks_batch([{
    'document_id': 'uuid',
    'chunk_index': 0,
    'chunk_text': 'content...',
    'embedding': [0.1, 0.2, ...]
}])

# Semantic search
results = store.search(query_embedding, top_k=5)
```

### Query Engine (`rag/query_engine.py`)

**RAG Query Flow:**
```
1. Generate query embedding (NVIDIA)
       ↓
2. Retrieve top-k chunks (vector similarity)
       ↓
3. Build context from chunks
       ↓
4. Generate answer (LLM with context)
```

**Example:**
```python
result = engine.query(
    question="What is machine learning?",
    top_k=5,
    temperature=0.3
)
# result.answer - Generated response
# result.sources - Retrieved chunks
```

## Streamlit Frontend (`streamlit/app.py`)

### Pages:

1. **Dashboard** - Pipeline health, staging/transform counts, processing trends
2. **Documents** - Upload, manage, view document inventory
3. **RAG Query** - Ask questions, see retrieved sources
4. **Analytics** - Query performance, document distribution, quality trends
5. **Pipeline** - Configuration, control pipeline execution

## Docker Deployment

### Services:

1. **postgres** - PostgreSQL 16 with pgvector
2. **streamlit** - Web UI (port 8501)
3. **etl_pipeline** - Batch processing runner

### Quick Start:

```bash
# Set NVIDIA API key
export NVIDIA_API_KEY=your-key-here

# Start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f streamlit

# Stop services
docker-compose down
```

### Access Points:
- **Streamlit**: http://localhost:8501
- **PostgreSQL**: localhost:5432 (rag_warehouse)

## Configuration (`config/config.yaml`)

```yaml
database:
  host: "localhost"
  port: 5432
  name: "rag_warehouse"

nvidia:
  embedding_model: "NV-Embed-QA"
  llm_model: "nvidia/llama-3.1-nemotron-70b-instruct"

etl:
  batch_size: 100
  parallel_workers: 4

rag:
  chunk_size: 1000
  chunk_overlap: 200
  top_k: 5
```

## Key Features

### Data Quality
- Checksum validation on ingest
- Quality scoring (0-100) based on content analysis
- Pipeline execution logging
- Error tracking and alerting

### Slowly Changing Dimensions
- Type 2 SCD for document dimension (tracks history)
- Valid from/to timestamps

### Vector Search
- pgvector for embeddings storage
- IVFFlat index for approximate nearest neighbor
- Cosine similarity ranking

### Monitoring
- Pipeline health dashboard
- Query latency percentiles (p50, p95, p99)
- Document processing trends

## Dependencies

### ETL Pipeline
```
psycopg2-binary>=2.9.9
numpy>=1.24.0
pandas>=2.0.0
requests>=2.31.0
pyyaml>=6.0
```

### Streamlit App
```
streamlit>=1.32.0
psycopg2-binary>=2.9.9
pandas>=2.0.0
plotly>=5.18.0
pillow>=10.0.0
```