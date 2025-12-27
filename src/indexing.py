import logging
import os
from pathlib import Path
from typing import List
import streamlit as st

from preprocessing.chunker import TextChunker
from preprocessing.loader import load_and_chunk_documents, load_and_chunk_file
from embeddings.embeddings import JinaEmbeddingsClient
from embeddings.vector_store import get_vector_store, FaissVectorStore
from schemas.chunks import TextChunk

logger = logging.getLogger(__name__)


class IndexingService:
    def __init__(
        self,
        jina_client: JinaEmbeddingsClient,
        vector_store: FaissVectorStore,
        chunker: TextChunker | None = None,
    ):
        self.jina_client = jina_client
        self.vector_store = vector_store
        self.chunker = chunker or TextChunker()

    # Batch indexing for a data directory
    async def index_documents(self, data_dir: str) -> int:
        """
        Load, chunk, embed, and index documents.

        :returns: number of chunks indexed
        """
        logger.info("Starting document indexing")

        chunks: List[TextChunk] = load_and_chunk_documents(
            data_dir=data_dir,
            chunker=self.chunker,
        )

        if not chunks:
            logger.warning("No chunks produced from documents")
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = await self.jina_client.embed_passages(texts)

        self.vector_store.add(embeddings, chunks)
        self.vector_store.save()

        logger.info(f"Indexed {len(chunks)} chunks")
        return len(chunks)

    # Single file indexing
    async def index_file(self, file_path: Path) -> int:
        """
        Load, chunk, embed, and index a single file.

        :returns: number of chunks indexed
        """
        logger.info(f"Indexing file: {file_path.name}")

        chunks: List[TextChunk] = load_and_chunk_file(
            file_path=file_path,
            chunker=self.chunker,
        )

        if not chunks:
            logger.warning(f"No chunks produced for file {file_path.name}")
            return 0

        for chunk in chunks[:3]:
            logger.info(f"[INDEX] chunk source={chunk.source}")

        texts = [chunk.text for chunk in chunks]
        embeddings = await self.jina_client.embed_passages(texts)

        self.vector_store.add(embeddings, chunks)
        self.vector_store.save()

        logger.info(f"Indexed {len(chunks)} chunks from {file_path.name}")
        return len(chunks)

# Factory
def getIndexingClient():
    api_key = st.secrets["JINA_API_KEY"]
    jina_client = JinaEmbeddingsClient(api_key)
    vector_store = get_vector_store()

    return IndexingService(jina_client, vector_store)
