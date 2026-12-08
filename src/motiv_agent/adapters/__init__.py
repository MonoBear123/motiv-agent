"""External port adapters (operator mocks, LLM/stub routers, and embeddings)."""

from motiv_agent.adapters.embeddings import (
    ApiEmbeddingAdapter,
    LocalEmbeddingAdapter,
    StubEmbeddingAdapter,
    create_embedding_adapter,
)
from motiv_agent.adapters.hybrid_retriever import HybridRetriever, load_kb_chunks
from motiv_agent.adapters.llm_router import LlmRouterAdapter, StubRouterAdapter
from motiv_agent.adapters.mock_api import MockBillingAdapter, MockTicketAdapter
from motiv_agent.adapters.qdrant_retriever import QdrantRetriever, text_to_sparse_vector
from motiv_agent.adapters.receipt_parser import (
    StubReceiptParserAdapter,
    VisionReceiptParserAdapter,
    create_receipt_parser_adapter,
)
from motiv_agent.adapters.stub_nlu import StubNLUAdapter

__all__ = [
    "ApiEmbeddingAdapter",
    "HybridRetriever",
    "LlmRouterAdapter",
    "LocalEmbeddingAdapter",
    "MockBillingAdapter",
    "MockTicketAdapter",
    "QdrantRetriever",
    "StubEmbeddingAdapter",
    "StubNLUAdapter",
    "StubReceiptParserAdapter",
    "StubRouterAdapter",
    "VisionReceiptParserAdapter",
    "create_embedding_adapter",
    "create_receipt_parser_adapter",
    "load_kb_chunks",
    "text_to_sparse_vector",
]
