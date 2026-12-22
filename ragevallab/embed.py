"""Local, free embeddings with fastembed."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from ragevallab import config


class Embedder:
    """Lazy wrapper around fastembed so unit tests never download a model."""

    def __init__(self, model_name: str = config.EMBED_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(
        self, texts: Iterable[str], batch_size: int = config.EMBED_BATCH
    ) -> Iterator[list[float]]:
        for vector in self.model.embed(list(texts), batch_size=batch_size):
            yield np.asarray(vector, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = next(iter(self.model.query_embed(query)))
        return np.asarray(vector, dtype=np.float32).tolist()

    @staticmethod
    def to_pgvector(vector: list[float]) -> str:
        return "[" + ",".join(f"{value:.7f}" for value in vector) + "]"
