import logging
from typing import Any, Dict, List
from llm.client import NvidiaClient
from schemas.chunks import TextChunk
from retrieval import RetrievalService, getRetrievalClient


logger = logging.getLogger(__name__)


class RAGService:
    """
    Retrieval-Augmented Generation service.

    Handles:
    - retrieval
    - context construction
    - prompt building
    """

    def __init__(
        self,
        top_k: int = 5,
    ):
        self.retrieval_service = getRetrievalClient()
        self.llm = NvidiaClient()
        self.top_k = top_k

    async def ask(self, query: str) -> Dict[str, Any]:
        """
        Build RAG prompt for a given query.

        :returns: dict containing system_prompt and user_query
        """
        logger.info(f"RAG ask invoked for query: {query}")

        # 1. Retrieve relevant chunks
        chunks = await self.retrieval_service.retrieve(query, self.top_k)

        logger.info(f"[RAG] Retrieved {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            logger.info(f"[RAG] Chunk {i}: source={chunk.source}, text_len={len(chunk.text)}")

        chunk_data = []
        for chunk in chunks:
            chunk_data.append({
                "doc_name": chunk.source,
                "chunk_text": chunk.text,
            })

        # Query rag agent to get response
        response = self.llm.generate_rag_answer(query, chunk_data)

        # 4. Return prompt payload (LLM-ready)
        return response
