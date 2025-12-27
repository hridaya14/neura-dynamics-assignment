import os
import logging
from typing import List

import faiss
import numpy as np

from schemas.chunks import TextChunk

logger = logging.getLogger(__name__)


class FaissVectorStore:
    """
    FAISS-based vector store for RAG retrieval.

    - Uses cosine similarity (IndexFlatIP)
    - Stores chunk metadata separately
    """

    def __init__(
        self,
        dim: int = 1024,
        index_path: str = "faiss.index",
        metadata_path: str = "faiss_chunks.npy",
    ):
        self.dim = dim
        self.index_path = index_path
        self.metadata_path = metadata_path

        self.index: faiss.Index = None
        self.chunks: List[TextChunk] = []

        self._load_or_create_index()

    # Index lifecycle

    def _load_or_create_index(self) -> None:
        """Load FAISS index and metadata if they exist, else create new."""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            logger.info("Loading existing FAISS index")
            self.index = faiss.read_index(self.index_path)
            self.chunks = np.load(self.metadata_path, allow_pickle=True).tolist()
        else:
            logger.info("Creating new FAISS index")
            self.index = faiss.IndexFlatIP(self.dim)
            self.chunks = []

    def save(self) -> None:
        """Persist index and metadata to disk."""
        faiss.write_index(self.index, self.index_path)
        np.save(self.metadata_path, np.array(self.chunks, dtype=object))
        logger.info("FAISS index and metadata saved")

    # Add embeddings

    def add(self, embeddings: List[List[float]], chunks: List[TextChunk]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch")

        vectors = np.array(embeddings).astype("float32")
        logger.info(f"[FAISS] Adding {vectors.shape} vectors")
        logger.info(f"[FAISS] Vector norm sample: {np.linalg.norm(vectors[0])}")

        faiss.normalize_L2(vectors)

        logger.info(f"[FAISS] chunks before add: {len(self.chunks)}")
        self.index.add(vectors)
        self.chunks.extend(chunks)
        logger.info(f"[FAISS] chunks after add: {len(self.chunks)}")

        logger.info(f"Added {len(chunks)} chunks to FAISS index")


    # Retrieval

    def search(
    self,
    query_embedding: List[float],
    top_k: int = 5,
    score_threshold: float | None = None,
    ) -> List[TextChunk]:

        logger.info(f"[FAISS] ntotal = {self.index.ntotal}")

        query = np.array([query_embedding]).astype("float32")
        logger.info(f"[FAISS] Query norm: {np.linalg.norm(query[0])}")


        faiss.normalize_L2(query)

        scores, indices = self.index.search(query, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score_threshold is not None and score < score_threshold:
                continue
            results.append(self.chunks[idx])

        logger.debug(f"Retrieved {len(results)} chunks")
        return results


_vector_store = None

def get_vector_store() -> FaissVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = FaissVectorStore()
    return _vector_store
