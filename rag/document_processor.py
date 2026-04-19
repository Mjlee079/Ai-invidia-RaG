"""
Document Processing Pipeline
=============================
Handles document ingestion, parsing, and preprocessing for RAG system.
Supports multiple file formats: PDF, TXT, CSV, JSON, DOCX, HTML
"""

import os
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Generator
import logging

logger = logging.getLogger(__name__)


class FileType(Enum):
    PDF = "pdf"
    TXT = "txt"
    CSV = "csv"
    JSON = "json"
    DOCX = "docx"
    HTML = "html"
    UNKNOWN = "unknown"


@dataclass
class Document:
    """Represents a processed document with metadata."""
    id: str
    source_file: str
    file_type: FileType
    title: str
    content: str
    metadata: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    char_count: int = 0
    word_count: int = 0

    def __post_init__(self):
        self.char_count = len(self.content)
        self.word_count = len(self.content.split())


@dataclass
class DocumentChunk:
    """Represents a chunk of a document for embedding."""
    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    char_start: int
    char_end: int
    metadata: dict = field(default_factory=dict)


class DocumentParser(ABC):
    """Abstract base class for document parsers."""

    @abstractmethod
    def parse(self, file_path: str) -> Document:
        """Parse a file and return a Document object."""
        pass

    @abstractmethod
    def can_parse(self, file_path: str) -> bool:
        """Check if this parser can handle the given file."""
        pass


class TextParser(DocumentParser):
    """Parser for plain text files."""

    def can_parse(self, file_path: str) -> bool:
        return file_path.lower().endswith('.txt')

    def parse(self, file_path: str) -> Document:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        return Document(
            id=generate_document_id(file_path),
            source_file=file_path,
            file_type=FileType.TXT,
            title=extract_title_from_path(file_path),
            content=content,
            metadata={'encoding': 'utf-8'}
        )


class CSVParser(DocumentParser):
    """Parser for CSV files."""

    def can_parse(self, file_path: str) -> bool:
        return file_path.lower().endswith('.csv')

    def parse(self, file_path: str) -> Document:
        import csv

        content_lines = []
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            headers = next(reader, None)
            content_lines.append(f"Headers: {', '.join(headers) if headers else 'None'}")

            for i, row in enumerate(reader):
                if i >= 1000:  # Limit rows for preview
                    content_lines.append(f"... ({reader.line_num - 1} total rows)")
                    break
                content_lines.append(' | '.join(str(cell) for cell in row))

        content = '\n'.join(content_lines)

        return Document(
            id=generate_document_id(file_path),
            source_file=file_path,
            file_type=FileType.CSV,
            title=extract_title_from_path(file_path),
            content=content,
            metadata={
                'headers': headers,
                'file_size': os.path.getsize(file_path)
            }
        )


class JSONParser(DocumentParser):
    """Parser for JSON files."""

    def can_parse(self, file_path: str) -> bool:
        return file_path.lower().endswith('.json')

    def parse(self, file_path: str) -> Document:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            data = json.load(f)

        # Extract text content based on common JSON structures
        if isinstance(data, str):
            content = data
        elif isinstance(data, list):
            content = '\n'.join(json.dumps(item) for item in data[:100])
        elif isinstance(data, dict):
            content = self._extract_text_from_dict(data)

        return Document(
            id=generate_document_id(file_path),
            source_file=file_path,
            file_type=FileType.JSON,
            title=extract_title_from_path(file_path),
            content=content,
            metadata={'keys': list(data.keys()) if isinstance(data, dict) else None}
        )

    def _extract_text_from_dict(self, d: dict, max_depth: int = 3, current_depth: int = 0) -> str:
        """Recursively extract text from nested dictionary."""
        if current_depth >= max_depth:
            return json.dumps(d)

        parts = []
        for key, value in d.items():
            if isinstance(value, str):
                parts.append(f"{key}: {value}")
            elif isinstance(value, (int, float, bool)):
                parts.append(f"{key}: {str(value)}")
            elif isinstance(value, dict):
                parts.append(f"{key}: {self._extract_text_from_dict(value, max_depth, current_depth + 1)}")
            elif isinstance(value, list):
                parts.append(f"{key}: {', '.join(str(v) for v in value[:10])}")

        return ' | '.join(parts)


class PDFParser(DocumentParser):
    """Parser for PDF files using pdfplumber or PyPDF2."""

    def can_parse(self, file_path: str) -> bool:
        return file_path.lower().endswith('.pdf')

    def parse(self, file_path: str) -> Document:
        try:
            import pdfplumber

            pages = []
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        pages.append(text)

            content = '\n\n'.join(pages)

        except ImportError:
            # Fallback to PyPDF2
            try:
                from PyPDF2 import PdfReader

                pages = []
                reader = PdfReader(file_path)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        pages.append(text)

                content = '\n\n'.join(pages)

            except ImportError:
                logger.warning("No PDF library available, using placeholder content")
                content = f"PDF file: {file_path} (PDF parsing library not installed)"

        return Document(
            id=generate_document_id(file_path),
            source_file=file_path,
            file_type=FileType.PDF,
            title=extract_title_from_path(file_path),
            content=content,
            metadata={'page_count': len(pages) if 'pages' in dir() else 0}
        )


class HTMLParser(DocumentParser):
    """Parser for HTML files."""

    def can_parse(self, file_path: str) -> bool:
        return file_path.lower().endswith(('.html', '.htm'))

    def parse(self, file_path: str) -> Document:
        from html.parser import HTMLParser

        class TextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.text_parts = []
                self.skip_tags = {'script', 'style', 'nav', 'header', 'footer'}

            def handle_data(self, data):
                text = data.strip()
                if text:
                    self.text_parts.append(text)

            def get_text(self):
                return ' '.join(self.text_parts)

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            html_content = f.read()

        extractor = TextExtractor()
        try:
            extractor.feed(html_content)
            content = extractor.get_text()
        except:
            # Strip HTML tags as fallback
            content = re.sub(r'<[^>]+>', ' ', html_content)
            content = ' '.join(content.split())

        return Document(
            id=generate_document_id(file_path),
            source_file=file_path,
            file_type=FileType.HTML,
            title=extract_title_from_path(file_path),
            content=content,
            metadata={'original_length': len(html_content)}
        )


class DocumentProcessor:
    """
    Main document processor that coordinates parsing and chunking.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.parsers: list[DocumentParser] = [
            TextParser(),
            CSVParser(),
            JSONParser(),
            HTMLParser(),
            PDFParser()
        ]

    def get_parser_for_file(self, file_path: str) -> Optional[DocumentParser]:
        """Find appropriate parser for a file."""
        for parser in self.parsers:
            if parser.can_parse(file_path):
                return parser
        return None

    def process_file(self, file_path: str) -> Optional[Document]:
        """Process a single file and return a Document."""
        parser = self.get_parser_for_file(file_path)

        if not parser:
            logger.warning(f"No parser found for: {file_path}")
            return None

        try:
            document = parser.parse(file_path)
            logger.info(f"Processed: {file_path} ({document.char_count} chars)")
            return document
        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            return None

    def process_directory(self, directory_path: str, extensions: Optional[list[str]] = None) -> list[Document]:
        """Process all files in a directory."""
        documents = []
        extensions = extensions or ['.txt', '.csv', '.json', '.pdf', '.html', '.htm']

        for root, _, files in os.walk(directory_path):
            for filename in files:
                if any(filename.lower().endswith(ext) for ext in extensions):
                    file_path = os.path.join(root, filename)
                    doc = self.process_file(file_path)
                    if doc:
                        documents.append(doc)

        return documents

    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """
        Split a document into overlapping chunks.
        Uses recursive character splitting that respects sentence boundaries.
        """
        content = document.content
        chunks = []

        if len(content) <= self.chunk_size:
            # Document fits in single chunk
            return [DocumentChunk(
                chunk_id=f"{document.id}_chunk_0",
                document_id=document.id,
                chunk_index=0,
                content=content,
                char_start=0,
                char_end=len(content),
                metadata={'chunk_size': len(content)}
            )]

        # Split by sentences when possible
        sentences = self._split_into_sentences(content)

        current_chunk = ""
        chunk_index = 0
        char_position = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if len(current_chunk) + sentence_len <= self.chunk_size:
                current_chunk += sentence + " "
            else:
                # Save current chunk
                if current_chunk.strip():
                    chunks.append(DocumentChunk(
                        chunk_id=f"{document.id}_chunk_{chunk_index}",
                        document_id=document.id,
                        chunk_index=chunk_index,
                        content=current_chunk.strip(),
                        char_start=char_position,
                        char_end=char_position + len(current_chunk),
                        metadata={'sentence_count': current_chunk.count('.')}
                    ))
                    chunk_index += 1

                    # Start new chunk with overlap
                    overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                    current_chunk = current_chunk[overlap_start:] + sentence + " "
                    char_position = char_position + overlap_start

        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append(DocumentChunk(
                chunk_id=f"{document.id}_chunk_{chunk_index}",
                document_id=document.id,
                chunk_index=chunk_index,
                content=current_chunk.strip(),
                char_start=char_position,
                char_end=char_position + len(current_chunk),
                metadata={'sentence_count': current_chunk.count('.')}
            ))

        return chunks

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences, preserving the sentence text."""
        # Common sentence endings
        sentence_endings = re.compile(r'(?<=[.!?])\s+')

        sentences = sentence_endings.split(text)

        # Also handle newlines as sentence separators in some cases
        result = []
        for sent in sentences:
            if '\n' in sent and len(sent) > 100:
                # Split long paragraphs by newlines
                result.extend(sent.split('\n'))
            else:
                result.append(sent)

        return [s for s in result if s.strip()]

    def process_and_chunk(self, file_path: str) -> tuple[Optional[Document], list[DocumentChunk]]:
        """
        Process a file and return both the document and its chunks.
        """
        document = self.process_file(file_path)

        if not document:
            return None, []

        chunks = self.chunk_document(document)
        logger.info(f"Created {len(chunks)} chunks from {file_path}")

        return document, chunks


# Utility functions
def generate_document_id(file_path: str) -> str:
    """Generate a unique document ID from file path."""
    import hashlib
    return hashlib.md5(file_path.encode()).hexdigest()[:16]


def extract_title_from_path(file_path: str) -> str:
    """Extract a readable title from file path."""
    filename = os.path.basename(file_path)
    title = os.path.splitext(filename)[0]
    # Convert underscores and camelcase to spaces
    title = re.sub(r'[_-]+', ' ', title)
    title = re.sub(r'([a-z])([A-Z])', r'\1 \2', title)
    return title.strip()


# Batch processing
class BatchDocumentProcessor:
    """Process multiple documents in batches with progress tracking."""

    def __init__(self, processor: DocumentProcessor, batch_size: int = 10):
        self.processor = processor
        self.batch_size = batch_size

    def process_files(self, file_paths: list[str],
                     progress_callback: Optional[callable] = None) -> tuple[list[Document], list[DocumentChunk]]:
        """
        Process multiple files with optional progress callback.
        Returns tuple of (documents, chunks)
        """
        documents = []
        all_chunks = []

        for i, file_path in enumerate(file_paths):
            doc, chunks = self.processor.process_and_chunk(file_path)

            if doc:
                documents.append(doc)
                all_chunks.extend(chunks)

            if progress_callback:
                progress_callback(i + 1, len(file_paths))

        return documents, all_chunks


# CLI usage example
if __name__ == "__main__":
    import sys

    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)

    if len(sys.argv) > 1:
        file_path = sys.argv[1]

        if os.path.isdir(file_path):
            print(f"Processing directory: {file_path}")
            documents = processor.process_directory(file_path)
            print(f"\nProcessed {len(documents)} documents")
            for doc in documents:
                print(f"  - {doc.title}: {doc.char_count} chars")
        else:
            print(f"Processing file: {file_path}")
            doc, chunks = processor.process_and_chunk(file_path)
            if doc:
                print(f"Title: {doc.title}")
                print(f"Characters: {doc.char_count}")
                print(f"Words: {doc.word_count}")
                print(f"Chunks: {len(chunks)}")
                for i, chunk in enumerate(chunks[:3]):
                    print(f"\n  Chunk {i}: {chunk.content[:100]}...")