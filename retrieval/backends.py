from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterable, List, Mapping, Protocol, Sequence

import requests

from arxiv_tools import ArxivGPTClient

from .catalog import MyBaseCatalog, RemoteMyBaseCatalog
from .types import SearchResult


DEFAULT_QDRANT_HOST = os.getenv("QDRANT_HOST", "127.0.0.1")
DEFAULT_QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
DEFAULT_QDRANT_COLLECTION = os.getenv("ARXIV_COLLECTION", "arxiv_robotics")  # arxiv_robotics has 2.6M papers including ML/AI
DEFAULT_MYBASE_CATALOG = os.getenv("MYBASE_CATALOG_PATH")
DEFAULT_MYBASE_CATALOG_URL = os.getenv("MYBASE_CATALOG_URL")
DEFAULT_MYBASE_SEARCH_URL = os.getenv("MYBASE_SEARCH_URL", "http://127.0.0.1:26337/search")


class RetrievalBackend(Protocol):
    def search(self, query: str, top_k: int) -> SearchResult:
        ...


class ArxivGPTBackend:
    def __init__(
        self,
        ssh_command: Sequence[str] | None = None,
        collection: str = DEFAULT_QDRANT_COLLECTION,
        timeout_seconds: int = 120,
    ) -> None:
        self.client = ArxivGPTClient(
            ssh_command=ssh_command,
            collection=collection,
            timeout_seconds=timeout_seconds,
        )
        self.collection = collection

    def search(self, query: str, top_k: int) -> SearchResult:
        payload = self.client.search(query=query, top_k=top_k)
        # Papers now include 'abstract' field from JSON mode
        return SearchResult(
            query=payload["query"],
            backend="arxivgpt",
            papers=payload["papers"],
            reported_count=payload.get("reported_count", len(payload["papers"])),
            collection=payload.get("collection", self.collection),
            raw_output=payload.get("raw_output"),
            metadata={"command_preview": payload.get("command_preview")},
        )


class DirectQdrantBackend:
    def __init__(
        self,
        host: str = DEFAULT_QDRANT_HOST,
        port: int = DEFAULT_QDRANT_PORT,
        collection: str = DEFAULT_QDRANT_COLLECTION,
        embedder: Callable[[str], Sequence[float]] | None = None,
        vector_name: str | None = None,
        search_kwargs: Mapping[str, Any] | None = None,
        embedding_model: str | None = None,
        api_key: str | None = None,
        https: bool = False,
        catalog_path: str | None = DEFAULT_MYBASE_CATALOG,
        catalog_url: str | None = DEFAULT_MYBASE_CATALOG_URL,
    ) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.http import models  # type: ignore
        except ImportError as exc:
            raise RuntimeError("DirectQdrantBackend requires qdrant-client to be installed.") from exc

        self._qdrant_models = models
        self.client = QdrantClient(host=host, port=port, api_key=api_key, https=https)
        self.collection = collection
        self.host = host
        self.port = port
        self.embedder = embedder
        self.vector_name = vector_name
        self.search_kwargs = dict(search_kwargs or {})
        self.embedding_model = embedding_model
        if catalog_path and catalog_url:
            raise ValueError("set only one of catalog_path or catalog_url")
        self.catalog = (
            MyBaseCatalog(catalog_path) if catalog_path
            else RemoteMyBaseCatalog(catalog_url) if catalog_url else None
        )

    def search(self, query: str, top_k: int) -> SearchResult:
        query_vector = self._embed_query(query)
        search_result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k * 3 if self.catalog else top_k,
            using=self.vector_name,
            **self.search_kwargs,
        )
        points = getattr(search_result, "points", search_result)
        papers = [self._point_to_paper(point, rank=idx + 1) for idx, point in enumerate(points)]
        if self.catalog:
            papers = self.catalog.hydrate(papers)
        papers = papers[:top_k]
        for rank, paper in enumerate(papers, 1):
            paper["rank"] = rank
        return SearchResult(
            query=query,
            backend="qdrant",
            papers=papers,
            reported_count=len(papers),
            collection=self.collection,
            metadata={"host": self.host, "port": self.port},
        )

    def _embed_query(self, query: str) -> Sequence[float] | Any:
        if self.embedder is not None:
            return self.embedder(query)
        if self.embedding_model:
            return self._qdrant_models.Document(text=query, model=self.embedding_model)
        raise RuntimeError(
            "DirectQdrantBackend needs either an embedder callable or an embedding_model for Qdrant fastembed."
        )

    def _point_to_paper(self, point: Any, rank: int) -> Dict[str, Any]:
        payload = dict(getattr(point, "payload", {}) or {})
        paper_id = str(
            payload.get("arxiv_id")
            or payload.get("id")
            or payload.get("paper_id")
            or getattr(point, "id", f"qdrant-{rank}")
        )
        title = str(payload.get("title") or payload.get("text") or payload.get("document") or paper_id)
        published = str(payload.get("published") or payload.get("date") or "")
        url = str(payload.get("url") or payload.get("pdf_url") or "")
        score = float(getattr(point, "score", 0.0) or 0.0)
        return {
            "rank": rank,
            "arxiv_id": paper_id,
            "published": published,
            "score": score,
            "title": title,
            "url": url,
            "abstract": str(payload.get("abstract") or ""),
            "payload": payload,
        }


class MyBaseBackend:
    """Dependency-light client for the reusable unified MyBase search module."""

    def __init__(
        self,
        url: str = DEFAULT_MYBASE_SEARCH_URL,
        timeout_seconds: int = 120,
        http: Any = requests,
        headers: Mapping[str, str] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.url = url
        self.timeout_seconds = timeout_seconds
        self.http = http
        self.headers = dict(headers or {})

    def search(self, query: str, top_k: int) -> SearchResult:
        kwargs = {"json": {"query": query, "limit": top_k}, "timeout": self.timeout_seconds}
        if self.headers:
            kwargs["headers"] = self.headers
        response = self.http.post(self.url, **kwargs)
        response.raise_for_status()
        payload = response.json()
        papers = []
        for index, item in enumerate(payload.get("results") or []):
            paper_id = str(item.get("paper_id") or item.get("document_id") or "")
            papers.append({
                "rank": index + 1,
                "arxiv_id": paper_id,
                "document_id": item.get("document_id"),
                "source": item.get("source"),
                "published": item.get("published") or item.get("source_version") or "",
                "score": float(item.get("score") or 0),
                "title": str(item.get("title") or paper_id),
                "url": str(item.get("url") or ""),
                "abstract": str(item.get("abstract") or ""),
                "authors": item.get("authors") or [],
                "categories": item.get("categories") or [],
                "payload": item,
            })
        return SearchResult(
            query=query,
            backend="mybase",
            papers=papers,
            reported_count=int(payload.get("result_count", len(papers))),
            collection=payload.get("collection"),
            metadata={"url": self.url, "schema": payload.get("schema")},
        )


class PicoBackend(MyBaseBackend):
    """Reusable economics tool; keeps model/collection/catalog ownership in PICO."""

    def __init__(self, url=None, **kwargs):
        api_key = kwargs.pop("api_key", None) or os.getenv("PICO_API_KEY")
        if not api_key:
            raise RuntimeError("PICO_API_KEY is required")
        super().__init__(url=url or os.getenv("PICO_SEARCH_URL", "http://127.0.0.1:26339/search"),
            headers={"Authorization": f"Bearer {api_key}"}, **kwargs)

    def search(self, query, top_k):
        result = super().search(query, top_k)
        if result.metadata.get("schema") != "pico-search-v1":
            raise RuntimeError("unexpected PICO tool schema")
        return SearchResult(query=result.query, backend="pico", papers=result.papers,
            reported_count=result.reported_count, collection=result.collection, metadata=result.metadata)


class CombinedBackend:
    """Searches both ArxivGPT (papers) and Parameter Golf submissions (Qdrant)."""

    def __init__(
        self,
        arxiv_kwargs: Mapping[str, Any] | None = None,
        pg_collection: str = "parameter_golf",
        pg_host: str = DEFAULT_QDRANT_HOST,
        pg_port: int = DEFAULT_QDRANT_PORT,
        collection: str | None = None,  # accept and forward to arxiv
        **extra_kwargs: Any,
    ) -> None:
        arxiv_kw = dict(arxiv_kwargs or {})
        if collection:
            arxiv_kw.setdefault("collection", collection)
        self.arxiv = ArxivGPTBackend(**arxiv_kw)
        self.pg_collection = pg_collection
        self.pg_host = pg_host
        self.pg_port = pg_port

    def _search_pg(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Embed query + search competition submissions via configured SSH transport."""
        try:
            import subprocess, json, tempfile, os
            remote_host = os.getenv("REMOTE_SEARCH_HOST", "").strip()
            if not remote_host:
                print("[CombinedBackend] REMOTE_SEARCH_HOST is not set; skipping remote PG search")
                return []
            # Write script to temp file, copy to remote host, and execute
            remote_script = (
                "import json, requests, sys\n"
                f"query_text = {json.dumps(query[:2000])}\n"
                f"embed_url = {json.dumps(f'http://{self.pg_host}:8003/embed')}\n"
                "emb_resp = requests.post(embed_url, json={'texts': [query_text]}, timeout=30)\n"
                "vector = emb_resp.json()['embeddings'][0]\n"
                "search_resp = requests.post(\n"
                f"    {json.dumps(f'http://{self.pg_host}:{self.pg_port}/collections/{self.pg_collection}/points/search')},\n"
                f"    json={{'vector': vector, 'limit': {top_k}, 'with_payload': True}},\n"
                "    timeout=10\n"
                ")\n"
                "print(json.dumps(search_resp.json()))\n"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(remote_script)
                script_path = f.name
            try:
                subprocess.run(["scp", "-q", script_path, f"{remote_host}:/tmp/_pg_combined.py"],
                               capture_output=True, timeout=15, check=True)
                result = subprocess.run(
                    ["ssh", remote_host, "python3", "/tmp/_pg_combined.py"],
                    capture_output=True, text=True, timeout=60,
                )
            finally:
                os.unlink(script_path)
            if result.returncode != 0:
                print(f"[CombinedBackend] SSH error: {result.stderr[:200]}")
                return []
            resp_data = json.loads(result.stdout.strip())
            hits = resp_data.get("result", [])
            papers = []
            for i, hit in enumerate(hits):
                p = hit.get("payload", {})
                papers.append({
                    "rank": i + 1,
                    "arxiv_id": f"pg_submission_{p.get('submission', 'unknown')}",
                    "title": f"[PG Submission] {p.get('submission', '')} ({p.get('type', '')})",
                    "score": hit.get("score", 0),
                    "published": "",
                    "url": "",
                    "payload": p,
                    "text_preview": p.get("text", "")[:500],
                })
            return papers
        except Exception as e:
            print(f"[CombinedBackend] PG search failed: {e}")
            return []

    def search(self, query: str, top_k: int) -> SearchResult:
        # Search both sources
        arxiv_result = self.arxiv.search(query, top_k=top_k)
        pg_papers = self._search_pg(query, top_k=min(top_k, 5))

        # Combine: PG submissions first (more relevant for competition), then arxiv
        combined_papers = pg_papers + arxiv_result.papers
        return SearchResult(
            query=query,
            backend="combined",
            papers=combined_papers[:top_k + 5],  # allow a few extra from PG
            reported_count=len(combined_papers),
            collection=f"combined(parameter_golf+{arxiv_result.collection})",
            metadata={
                "pg_hits": len(pg_papers),
                "arxiv_hits": len(arxiv_result.papers),
            },
        )


class HippoRAGBackend:
    """OPT-IN backend that uses a HippoRAG 2 knowledge-graph for multi-hop retrieval.

    The graph is built offline by an OpenIE pipeline outside this repository,
    then this backend reads from it. If init fails or the graph is missing, fall
    back to a caller-provided fallback or `DirectQdrantBackend`.

    Activate via `BACKEND=hipporag`; the default backend is `mybase` (see
    `create_backend`).
    """

    def __init__(
        self,
        graph_dir: str | None = None,
        fallback: RetrievalBackend | None = None,
        **kwargs: Any,
    ) -> None:
        self.graph_dir = graph_dir or os.getenv("HIPPORAG_DIR", "./hipporag-index")
        self.fallback = fallback
        self._client = None
        self._init_error: str | None = None
        try:
            from hipporag import HippoRAG  # type: ignore  # only if installed
            if not os.path.isdir(self.graph_dir):
                raise FileNotFoundError(f"HippoRAG dir missing: {self.graph_dir}")
            self._client = HippoRAG(save_dir=self.graph_dir, **kwargs)
        except Exception as exc:  # noqa: BLE001 — wide on purpose, must not block
            self._init_error = str(exc)
            print(f"[HippoRAGBackend] init failed → falling back: {exc}")

    def search(self, query: str, top_k: int) -> SearchResult:
        if self._client is not None:
            try:
                # HippoRAG 2 API: retrieve(queries=[q], num_to_retrieve=K) returns chunks
                resp = self._client.retrieve(queries=[query], num_to_retrieve=top_k)
                # Adapt to SearchResult (defensive — HippoRAG output shape may evolve)
                papers = []
                for r in (resp[0] if resp else []):
                    papers.append({
                        "rank": len(papers) + 1,
                        "arxiv_id": str(r.get("doc_id") or r.get("id") or ""),
                        "title": str(r.get("title") or ""),
                        "score": float(r.get("score", 0.0)),
                        "url": str(r.get("url") or ""),
                        "payload": dict(r),
                    })
                return SearchResult(
                    query=query,
                    backend="hipporag",
                    papers=papers,
                    reported_count=len(papers),
                    collection="hipporag-arxiv",
                    metadata={"graph_dir": self.graph_dir},
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[HippoRAGBackend] search failed → fallback: {exc}")

        # Fallback path — never break Frankenstein
        if self.fallback is None:
            self.fallback = DirectQdrantBackend()
        result = self.fallback.search(query, top_k)
        return SearchResult(
            query=result.query,
            backend=f"hipporag-fallback({result.backend})",
            papers=result.papers,
            reported_count=result.reported_count,
            collection=result.collection,
            metadata={**(result.metadata or {}), "hipporag_init_error": self._init_error},
        )


def create_backend(name: str = "mybase", **kwargs: Any) -> RetrievalBackend:
    # Default backend is MyBase (:26337); explicit ArxivGPT SSH is opt-in.
    normalized = name.strip().lower()
    if normalized in {"arxivgpt", "arxiv", "ssh"}:
        return ArxivGPTBackend(**kwargs)
    if normalized in {"qdrant", "direct_qdrant", "direct"}:
        return DirectQdrantBackend(**kwargs)
    if normalized in {"mybase", "archive", "unified"}:
        return MyBaseBackend(**kwargs)
    if normalized in {"pico", "finance_tool"}:
        return PicoBackend(**kwargs)
    if normalized in {"combined", "pg", "parameter_golf"}:
        return CombinedBackend(**kwargs)
    if normalized in {"hipporag", "hippo"}:
        return HippoRAGBackend(**kwargs)
    raise ValueError(f"Unsupported retrieval backend: {name}")
