# RAG/AI Data Warehouse System Specification

## Overview
A production-ready RAG (Retrieval Augmented Generation) system with complete data warehouse infrastructure using PostgreSQL, Docker, Streamlit, and NVIDIA AI stack.

## Architecture Components

### 1. Data Warehouse Layer (PostgreSQL)
- **staging schema**: Raw data ingestion (ELT)
- **transform schema**: Data transformations and清洗
- **warehouse schema**: Business-ready data marts
- **analytics schema**: OLAP cubes and aggregates

### 2. ETL/ELT Pipeline Engine
- PostgreSQL-based orchestration
- Airflow-style task dependencies
- Data quality checks and validation
- Incremental and full load support

### 3. RAG System Components
- **Document Ingestion Pipeline**: PDF, TXT, CSV, JSON loaders
- **Chunking & Embedding**: Text splitting, NVIDIA embeddings
- **Vector Store**: pgvector for semantic search
- **Inference**: NVIDIA NIM for LLM inference

### 4. Streamlit Frontend
- Data pipeline monitoring dashboard
- RAG query interface
- Document upload and management
- Analytics visualizations

### 5. Docker Infrastructure
- PostgreSQL + pgvector
- Streamlit app
- ETL pipeline runner
- NVIDIA inference server

## Directory Structure
```
/data-warehouse
├── docker-compose.yml
├── Dockerfile.etl
├── Dockerfile.streamlit
├── config/
│   └── config.yaml
├── sql/
│   ├── schemas.sql
│   ├── etl_functions.sql
│   └── views.sql
├── etl/
│   ├── pipeline.py
│   ├── extractors/
│   ├── transformers/
│   └── loaders/
├── rag/
│   ├── document_processor.py
│   ├── embedding_generator.py
│   ├── vector_store.py
│   └── query_engine.py
├── streamlit/
│   ├── app.py
│   ├── pages/
│   └── components/
└── tests/
```