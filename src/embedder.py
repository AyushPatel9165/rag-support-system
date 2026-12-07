"""Embedding wrapper around SentenceTransformer."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings


class Embedder:
    """Generates normalized dense vector embeddings using SentenceTransformer."""

    def __init__(self, model_name: str = settings.EMBED_MODEL) -> None:
        """Initialize the SentenceTransformer model.

        Args:
            model_name: HuggingFace / sentence-transformers model identifier.
        """
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Encode a list of strings into a float32 2D numpy array.

        Args:
            texts: Input texts to embed.
            normalize: Whether to L2-normalize embeddings for cosine similarity.

        Returns:
            A 2D float32 numpy array of shape (len(texts), embedding_dim).
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode a single query string into a 2D float32 array of shape (1, dim)."""
        return self.encode([text], normalize=normalize)
