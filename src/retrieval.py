import logging
import os
from typing import List

from embeddings.embeddings import JinaEmbeddingsClient
from embeddings.vector_store import FaissVectorStore, get_vector_store
from schemas.chunks import TextChunk

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Handles query embedding and vector similarity search.
    """

    def __init__(
        self,
        jina_client: JinaEmbeddingsClient,
        vector_store: FaissVectorStore,
    ):
        self.jina_client = jina_client
        self.vector_store = vector_store

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[TextChunk]:
        """
        Embed query and retrieve top-k relevant chunks.
        """
        logger.info(f"Retrieving top-{top_k} chunks for query")

        query_embedding = await self.jina_client.embed_query(query)

        chunks = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        logger.info(f"Retrieved {len(chunks)} chunks")
        return chunks

def getRetrievalClient():
    api_key = os.environ["JINA_API_KEY"]
    jina_client = JinaEmbeddingsClient(api_key)
    vector_store = get_vector_store()

    return RetrievalService(jina_client, vector_store)
