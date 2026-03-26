"""Pipeline module for document ingestion and query answering."""

from ultron.pipeline.ingest_pipeline import IngestPipeline
from ultron.pipeline.query_pipeline import QueryPipeline

__all__ = [
    "IngestPipeline",
    "QueryPipeline",
]
