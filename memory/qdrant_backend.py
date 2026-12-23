from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Mapping, Sequence
from uuid import uuid4


DEFAULT_MEMORY_COLLECTION = os.getenv("MEMORY_QDRANT_COLLECTION", "parameter_golf_memory")
DEFAULT_MEMORY_HOST = os.getenv("MEMORY_QDRANT_HOST", os.getenv("QDRANT_HOST", "127.0.0.1"))
DEFAULT_MEMORY_PORT = int(os.getenv("MEMORY_QDRANT_PORT", os.getenv("QDRANT_PORT", "6333")))


class ResearchMemoryQdrantBackend:
    def __init__(
        self,
        host: str = DEFAULT_MEMORY_HOST,
        port: int = DEFAULT_MEMORY_PORT,
        collection: str = DEFAULT_MEMORY_COLLECTION,
        embedder: Callable[[str], Sequence[float]] | None = None,
        embedding_model: str | None = None,
        vector_name: str | None = None,
        api_key: str | None = None,
        https: bool = False,
        vector_size: int | None = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.http import models  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ResearchMemoryQdrantBackend requires qdrant-client to be installed.") from exc

        self.models = models
        self.client = QdrantClient(host=host, port=port, api_key=api_key, https=https)
        self.collection = collection
        self.host = host
        self.port = port
        self.embedder = embedder
        self.embedding_model = embedding_model
        self.vector_name = vector_name
        self.vector_size = vector_size

    def ensure_collection(self, vector_size: int | None = None) -> None:
        size = vector_size or self.vector_size
        if size is None:
            raise ValueError("vector_size is required when creating the memory collection.")
        existing = {item.name for item in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=self.models.VectorParams(
                size=size,
                distance=self.models.Distance.COSINE,
            ),
        )

    def upsert_record(
        self,
        text: str,
        payload: Mapping[str, Any],
        point_id: str | None = None,
    ) -> str:
        vector = self._embed_query(text)
        record_id = point_id or str(uuid4())
        self.client.upsert(
            collection_name=self.collection,
            points=[
                self.models.PointStruct(
                    id=record_id,
                    vector=vector,
                    payload=dict(payload),
                )
            ],
        )
        return record_id

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        vector = self._embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=limit,
            using=self.vector_name,
        )
        points = getattr(response, "points", response)
        results: List[Dict[str, Any]] = []
        for point in points:
            results.append(
                {
                    "id": getattr(point, "id", None),
                    "score": float(getattr(point, "score", 0.0) or 0.0),
                    "payload": dict(getattr(point, "payload", {}) or {}),
                }
            )
        return results

    def _embed_query(self, text: str) -> Sequence[float] | Any:
        if self.embedder is not None:
            return self.embedder(text)
        if self.embedding_model:
            return self.models.Document(text=text, model=self.embedding_model)
        raise RuntimeError(
            "ResearchMemoryQdrantBackend needs either an embedder callable or an embedding_model."
        )
