"""
RAG AI Data Warehouse - Streamlit Frontend
==========================================
Data pipeline monitoring and RAG query interface.
"""

import os
import sys
import time
from datetime import datetime, timedelta
import streamlit as st
import psycopg2
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# Add project paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'etl'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rag'))

# Page configuration
st.set_page_config(
    page_title="RAG AI Data Warehouse",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
    }
    .status-pending { color: #ff9800; }
    .status-success { color: #4caf50; }
    .status-error { color: #f44336; }
    .pipeline-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# Database connection
@st.cache_resource
def get_database_connection():
    """Get cached database connection."""
    database_url = os.getenv(
        'DATABASE_URL',
        'postgresql://warehouse_user:warehouse_pass@localhost:5432/rag_warehouse'
    )
    return psycopg2.connect(database_url)


def get_pipeline_health():
    """Get pipeline health metrics from database."""
    conn = get_database_connection()
    health = {}

    try:
        with conn.cursor() as cur:
            # Staging counts
            cur.execute("""
                SELECT status, COUNT(*) as count
                FROM staging.documents
                GROUP BY status
            """)
            for row in cur.fetchall():
                health[f'staging_{row[0]}'] = row[1]

            # Transform counts
            cur.execute("""
                SELECT transform_status, COUNT(*) as count
                FROM transform.documents
                GROUP BY transform_status
            """)
            for row in cur.fetchall():
                health[f'transform_{row[0]}'] = row[1]

            # Warehouse documents
            cur.execute("SELECT COUNT(*) FROM warehouse.dim_document WHERE is_active = true")
            health['warehouse_documents'] = cur.fetchone()[0]

            # RAG chunks
            cur.execute("SELECT COUNT(*) FROM rag.document_chunks WHERE embedding IS NOT NULL")
            health['rag_chunks'] = cur.fetchone()[0]

            # RAG queries
            cur.execute("SELECT COUNT(*) FROM warehouse.fact_rag_queries")
            health['total_queries'] = cur.fetchone()[0]

    finally:
        conn.close()

    return health


def get_processing_trend(days: int = 7):
    """Get processing trend over time."""
    conn = get_database_connection()

    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    DATE(created_at) as date,
                    COUNT(*) as document_count,
                    AVG(processing_time_ms) as avg_time,
                    SUM(error_count) as errors
                FROM warehouse.fact_document_processing
                WHERE created_at >= CURRENT_DATE - INTERVAL '%s days'
                GROUP BY DATE(created_at)
                ORDER BY date
            """, (days,))

            rows = cur.fetchall()
            return [
                {'date': row[0], 'documents': row[1], 'avg_time': row[2], 'errors': row[3]}
                for row in rows
            ]
    finally:
        conn.close()


def get_query_performance():
    """Get query performance metrics."""
    conn = get_database_connection()

    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    DATE(created_at) as date,
                    COUNT(*) as query_count,
                    AVG(latency_ms) as avg_latency,
                    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) as p95_latency
                FROM warehouse.fact_rag_queries
                WHERE created_at >= CURRENT_DATE - INTERVAL '7 days'
                GROUP BY DATE(created_at)
                ORDER BY date
            """)
            rows = cur.fetchall()
            return [
                {'date': row[0], 'queries': row[1], 'avg_latency': row[2], 'p95_latency': row[3]}
                for row in rows
            ]
    finally:
        conn.close()


def get_document_list(limit: int = 50):
    """Get recent documents."""
    conn = get_database_connection()

    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    id, title, source_file, file_type,
                    char_count, word_count, quality_score,
                    valid_from
                FROM warehouse.dim_document
                WHERE is_active = true
                ORDER BY valid_from DESC
                LIMIT %s
            """, (limit,))

            columns = ['id', 'title', 'source_file', 'file_type', 'chars', 'words', 'quality', 'created']
            return [dict(zip(columns, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def get_recent_queries(limit: int = 20):
    """Get recent RAG queries."""
    conn = get_database_connection()

    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    id, query_text, response_text,
                    retrieval_score, latency_ms, created_at
                FROM warehouse.fact_rag_queries
                ORDER BY created_at DESC
                LIMIT %s
            """, (limit,))

            columns = ['id', 'query', 'response', 'score', 'latency', 'created']
            return [dict(zip(columns, row)) for row in cur.fetchall()]
    finally:
        conn.close()


# Sidebar navigation
st.sidebar.title("🏢 RAG Data Warehouse")
st.sidebar.image("https://via.placeholder.com/150x60?text=RAG+AI", width=150)

page = st.sidebar.radio(
    "Navigation",
    ["📊 Dashboard", "📄 Documents", "🔍 RAG Query", "📈 Analytics", "⚙️ Pipeline"]
)

# Main content
if page == "📊 Dashboard":
    st.markdown('<h1 class="main-header">Data Warehouse Dashboard</h1>', unsafe_allow_html=True)

    # Get current health
    health = get_pipeline_health()

    # Top metrics row
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Pending in Staging",
            health.get('staging_pending', 0),
            delta=None,
            delta_color="off"
        )

    with col2:
        st.metric(
            "Processed",
            health.get('staging_processed', 0),
            delta=None,
            delta_color="normal"
        )

    with col3:
        st.metric(
            "Active Documents",
            health.get('warehouse_documents', 0),
            delta=None,
            delta_color="normal"
        )

    with col4:
        st.metric(
            "RAG Chunks",
            health.get('rag_chunks', 0),
            delta=None,
            delta_color="normal"
        )

    with col5:
        st.metric(
            "Total Queries",
            health.get('total_queries', 0),
            delta=None,
            delta_color="normal"
        )

    st.divider()

    # Pipeline status section
    st.subheader("Pipeline Status")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Staging Layer")
        staging_data = {
            'Pending': health.get('staging_pending', 0),
            'Validated': health.get('staging_validated', 0),
            'Processed': health.get('staging_processed', 0),
            'Error': health.get('staging_error', 0)
        }
        fig = px.pie(
            values=list(staging_data.values()),
            names=list(staging_data.keys()),
            title="Document Status Distribution",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Transform Layer")
        transform_data = {
            'Completed': health.get('transform_completed', 0),
            'Pending': health.get('transform_pending', 0),
            'Failed': health.get('transform_failed', 0)
        }
        fig = px.bar(
            x=list(transform_data.keys()),
            y=list(transform_data.values()),
            title="Transform Status",
            color=list(transform_data.keys()),
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        st.plotly_chart(fig, use_container_width=True)

    # Processing trend
    st.subheader("Processing Trend")
    trend_data = get_processing_trend(7)

    if trend_data:
        df_trend = {
            'Date': [d['date'] for d in trend_data],
            'Documents': [d['documents'] for d in trend_data],
            'Avg Time (ms)': [d['avg_time'] for d in trend_data],
            'Errors': [d['errors'] for d in trend_data]
        }
        fig = px.line(
            df_trend,
            x='Date',
            y='Documents',
            title="Documents Processed Over Time",
            markers=True
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No processing data available yet. Process some documents to see trends.")


elif page == "📄 Documents":
    st.markdown('<h1 class="main-header">Document Management</h1>', unsafe_allow_html=True)

    # Document upload section
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=['txt', 'csv', 'json', 'pdf'],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.success(f"Ready to process: {uploaded_file.name}")

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("Process Uploaded Files"):
            st.info("Processing would be triggered here...")
            st.session_state['processing'] = True

    with col2:
        if st.button("Refresh Document List"):
            st.rerun()

    st.divider()

    # Document list
    st.subheader("Document Inventory")

    docs = get_document_list(50)

    if docs:
        # Create display table
        import pandas as pd
        df_docs = pd.DataFrame(docs)
        df_docs['title'] = df_docs['title'].str[:50] + '...'
        df_docs['quality'] = df_docs['quality'].round(1)
        df_docs['created'] = pd.to_datetime(df_docs['created']).dt.strftime('%Y-%m-%d %H:%M')

        st.dataframe(
            df_docs,
            column_config={
                "title": st.column_config.TextColumn("Title", width="medium"),
                "file_type": st.column_config.TextColumn("Type"),
                "chars": st.column_config.NumberColumn("Characters"),
                "words": st.column_config.NumberColumn("Words"),
                "quality": st.column_config.NumberColumn("Quality Score"),
                "created": st.column_config.TextColumn("Created")
            },
            hide_index=True,
            use_container_width=True
        )
    else:
        st.info("No documents in the warehouse yet. Upload and process some documents to get started.")


elif page == "🔍 RAG Query":
    st.markdown('<h1 class="main-header">RAG Query Interface</h1>', unsafe_allow_html=True)

    # Query input
    question = st.text_area(
        "Ask a question about your documents:",
        placeholder="What information are you looking for?",
        height=100
    )

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        top_k = st.slider("Retrieved chunks", 1, 20, 5)

    with col2:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)

    with col3:
        use_rerank = st.checkbox("Use reranking", value=True)

    if st.button("🔍 Run Query", type="primary") and question:
        with st.spinner("Processing query..."):
            # Simulate query (in real implementation, use actual QueryEngine)
            time.sleep(1)

            st.subheader("Results")

            # Placeholder for actual RAG result
            st.info("Query processing would execute the full RAG pipeline here.")

            # Show what would be retrieved
            st.markdown("""
            **Process:**
            1. Generate query embedding using NVIDIA NIM
            2. Retrieve top-k similar chunks from vector store
            3. Build context from retrieved chunks
            4. Generate answer using LLM
            """)

    st.divider()

    # Recent queries
    st.subheader("Recent Queries")
    queries = get_recent_queries(10)

    for q in queries:
        with st.expander(f"Q: {q['query'][:80]}...", expanded=False):
            st.markdown(f"**Query:** {q['query']}")
            st.markdown(f"**Response:** {q['response'][:200] if q['response'] else 'N/A'}...")
            col1, col2 = st.columns(2)
            with col1:
                st.caption(f"Relevance: {q['score']:.2f}" if q['score'] else "N/A")
            with col2:
                st.caption(f"Latency: {q['latency']:.0f}ms" if q['latency'] else "N/A")


elif page == "📈 Analytics":
    st.markdown('<h1 class="main-header">Analytics & Reporting</h1>', unsafe_allow_html=True)

    # Query performance
    st.subheader("Query Performance (7 days)")
    query_perf = get_query_performance()

    if query_perf:
        df_perf = {
            'Date': [d['date'] for d in query_perf],
            'Queries': [d['queries'] for d in query_perf],
            'Avg Latency': [d['avg_latency'] for d in query_perf],
            'P95 Latency': [d['p95_latency'] for d in query_perf]
        }

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_perf['Date'], y=df_perf['Queries'], name="Query Count", line=dict(color='blue')))
        fig.add_trace(go.Scatter(x=df_perf['Date'], y=df_perf['Avg Latency'], name="Avg Latency (ms)", yaxis="y2", line=dict(color='green')))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Latency (ms)"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No query data available yet.")

    st.divider()

    # Document analytics
    st.subheader("Document Analytics")

    col1, col2 = st.columns(2)

    with col1:
        conn = get_database_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT file_type, COUNT(*) as count
                    FROM warehouse.dim_document
                    WHERE is_active = true
                    GROUP BY file_type
                """)
                types = cur.fetchall()
                if types:
                    fig = px.pie(
                        values=[t[1] for t in types],
                        names=[t[0] for t in types],
                        title="Documents by Type"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        finally:
            conn.close()

    with col2:
        conn = get_database_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT language, COUNT(*) as count
                    FROM warehouse.dim_document
                    WHERE is_active = true
                    GROUP BY language
                    ORDER BY count DESC
                    LIMIT 10
                """)
                langs = cur.fetchall()
                if langs:
                    fig = px.bar(
                        x=[l[0] for l in langs],
                        y=[l[1] for l in langs],
                        title="Documents by Language"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        finally:
            conn.close()

    st.divider()

    # Quality distribution
    st.subheader("Quality Score Distribution")

    conn = get_database_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT quality_score FROM warehouse.dim_document WHERE is_active = true
            """)
            scores = [r[0] for r in cur.fetchall()]
            if scores:
                fig = px.histogram(scores, nbins=20, title="Document Quality Scores")
                st.plotly_chart(fig, use_container_width=True)
    finally:
        conn.close()


elif page == "⚙️ Pipeline":
    st.markdown('<h1 class="main-header">Pipeline Configuration</h1>', unsafe_allow_html=True)

    # Pipeline controls
    st.subheader("Pipeline Controls")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("▶️ Run Full Pipeline", type="primary"):
            st.info("Pipeline execution would start...")

    with col2:
        if st.button("⏸️ Pause Pipeline"):
            st.warning("Pipeline pause requested")

    with col3:
        if st.button("🔄 Reset Pipeline"):
            st.error("Pipeline reset would be executed")

    st.divider()

    # Pipeline configuration
    st.subheader("Pipeline Configuration")

    col1, col2 = st.columns(2)

    with col1:
        batch_size = st.number_input("Batch Size", value=100, min_value=1, max_value=1000)
        parallel_workers = st.number_input("Parallel Workers", value=4, min_value=1, max_value=16)

    with col2:
        chunk_size = st.number_input("Chunk Size (chars)", value=1000, min_value=100, max_value=10000)
        chunk_overlap = st.number_input("Chunk Overlap", value=200, min_value=0, max_value=500)

    if st.button("Save Configuration"):
        st.success("Configuration saved!")

    st.divider()

    # Pipeline status
    st.subheader("Current Pipeline Status")

    health = get_pipeline_health()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Staging", health.get('staging_pending', 0), "pending")

    with col2:
        st.metric("Transform", health.get('transform_pending', 0), "pending")

    with col3:
        st.metric("Warehouse", health.get('warehouse_documents', 0), "active")

    with col4:
        st.metric("RAG Chunks", health.get('rag_chunks', 0), "indexed")

    st.divider()

    # ETL Functions status
    st.subheader("ETL Functions")

    conn = get_database_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT table_name, check_type, passed, error_message, checked_at
                FROM staging.data_quality_log
                ORDER BY checked_at DESC
                LIMIT 20
            """)
            logs = cur.fetchall()

            if logs:
                for log in logs:
                    status = "✅" if log[2] else "❌"
                    st.write(f"{status} [{log[4].strftime('%Y-%m-%d %H:%M')}] {log[0]}.{log[1]}: {'Success' if log[2] else log[3]}")
            else:
                st.info("No pipeline logs yet.")
    finally:
        conn.close()

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### System Information")
st.sidebar.caption(f"Database: rag_warehouse")
st.sidebar.caption(f"PostgreSQL + pgvector")
st.sidebar.caption(f"NVIDIA AI Stack")