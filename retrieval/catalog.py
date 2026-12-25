from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path
from typing import Any, Sequence

import requests


class MyBaseCatalog:
    """Hydrate compact Qdrant hits from the immutable MyBase document catalog."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    def hydrate(self, papers: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        document_ids = list(dict.fromkeys(
            str(paper.get("payload", {}).get("document_id") or "")
            for paper in papers if paper.get("payload", {}).get("document_id")
        ))
        if not document_ids:
            return list(papers)
        placeholders = ",".join("?" for _ in document_ids)
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(documents)")}
            abstract_column = "abstract_zlib" if "abstract_zlib" in columns else "abstract"
            rows = connection.execute(
                f"""SELECT document_id, source, source_version, title, {abstract_column},
                           authors_json, categories_json, doi, paper_id, url
                    FROM documents WHERE document_id IN ({placeholders})""",
                document_ids,
            )
            by_id = {row[0]: row for row in rows}
        finally:
            connection.close()
        hydrated: list[dict[str, Any]] = []
        seen: set[str] = set()
        for paper in papers:
            payload = paper.get("payload", {})
            document_id = str(payload.get("document_id") or "")
            if document_id and document_id in seen:
                continue
            row = by_id.get(document_id)
            value = dict(paper)
            if row:
                raw_categories = row[6]
                categories = json.loads(raw_categories) if raw_categories else []
                if abstract_column == "abstract_zlib" and row[4] is not None:
                    abstract = zlib.decompress(row[4]).decode()
                else:
                    abstract = row[4] or ""
                raw_authors = row[5]
                authors = json.loads(raw_authors) if raw_authors else []
                value.update({
                    "arxiv_id": row[8], "paper_id": row[8], "published": row[2],
                    "title": row[3], "abstract": abstract, "url": row[9], "source": row[1],
                    "authors": authors, "categories": categories, "doi": row[7],
                })
            hydrated.append(value)
            if document_id:
                seen.add(document_id)
        return hydrated


class RemoteMyBaseCatalog:
    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout

    def hydrate(self, papers: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        document_ids = list(dict.fromkeys(
            str(paper.get("payload", {}).get("document_id") or "")
            for paper in papers if paper.get("payload", {}).get("document_id")
        ))
        if not document_ids:
            return list(papers)
        response = requests.post(
            self.url, json={"document_ids": document_ids}, timeout=self.timeout,
        )
        response.raise_for_status()
        documents = {item["document_id"]: item for item in response.json()["documents"]}
        hydrated: list[dict[str, Any]] = []
        seen: set[str] = set()
        for paper in papers:
            document_id = str(paper.get("payload", {}).get("document_id") or "")
            if document_id and document_id in seen:
                continue
            value = dict(paper)
            value.update(documents.get(document_id, {}))
            if document_id:
                value["arxiv_id"] = value.get("paper_id") or value.get("arxiv_id")
                seen.add(document_id)
            hydrated.append(value)
        return hydrated
