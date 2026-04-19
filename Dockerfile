# Main RAG Data Warehouse Dockerfile
FROM nvidia/cuda:12.4-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy all requirements
COPY requirements.etl.txt ./requirements.etl.txt
COPY requirements.streamlit.txt ./requirements.streamlit.txt

# Install base Python dependencies
RUN pip3 install --no-cache-dir -r requirements.etl.txt -r requirements.streamlit.txt

# Copy project code
COPY sql/ ./sql/
COPY etl/ ./etl/
COPY rag/ ./rag/
COPY streamlit/ ./streamlit/
COPY config/ ./config/

ENV PYTHONPATH=/app

EXPOSE 8501

CMD ["streamlit", "run", "streamlit/app.py", "--server.address", "0.0.0.0"]