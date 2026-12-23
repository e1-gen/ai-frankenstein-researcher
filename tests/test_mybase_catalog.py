import json
import sqlite3
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import Mock, patch

from retrieval.catalog import MyBaseCatalog, RemoteMyBaseCatalog
from retrieval.multi_hop import MultiHopSearcher
from retrieval.types import SearchResult


class FakeBackend:
    def search(self, query, top_k):
        return SearchResult(
            query=query, backend="fake", collection="unified", reported_count=1,
            papers=[{
                "arxiv_id": "1", "title": "Opaque title", "score": 0.9,
                "published": "2026-01-01", "url": "u",
                "abstract": "The method uses ternary quantization and reports instability limitations.",
            }],
        )


class MyBaseCatalogTest(unittest.TestCase):
    def test_hydrates_and_deduplicates_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.sqlite"
            db = sqlite3.connect(path)
            db.execute("""CREATE TABLE documents (
                document_id TEXT PRIMARY KEY, source TEXT, source_version TEXT, title TEXT,
                abstract_zlib BLOB, authors_json TEXT, categories_json TEXT, doi TEXT,
                paper_id TEXT, url TEXT
            )""")
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("arxiv:1", "arxiv", "2026-01-01", "Title", zlib.compress(b"Abstract"), json.dumps(["A"]),
                 json.dumps(["cs.AI"]), None, "1", "https://arxiv.org/abs/1"),
            )
            db.commit()
            db.close()
            result = MyBaseCatalog(path).hydrate([
                {"payload": {"document_id": "arxiv:1"}, "score": 0.9},
                {"payload": {"document_id": "arxiv:1"}, "score": 0.8},
            ])
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["abstract"], "Abstract")
            self.assertEqual(result[0]["arxiv_id"], "1")

    def test_multihop_keeps_abstract_for_reflection_and_synthesis(self):
        artifact = MultiHopSearcher(FakeBackend(), max_hops=1, top_k_per_query=1).search("tiny model")
        self.assertIn("ternary quantization", artifact.evidences[0]["abstract"])
        self.assertIn("quantization", artifact.technique_families)
        self.assertIn("abstract", artifact.papers[0])

    @patch("retrieval.catalog.requests.post")
    def test_remote_catalog_hydrates_compact_qdrant_hit(self, post):
        response = Mock()
        response.json.return_value = {"documents": [{
            "document_id": "arxiv:1", "paper_id": "1", "title": "Title",
            "abstract": "Remote evidence", "published": "2026-01-01", "url": "u",
        }]}
        post.return_value = response
        result = RemoteMyBaseCatalog("http://catalog/documents").hydrate([
            {"payload": {"document_id": "arxiv:1"}, "score": 0.9},
        ])
        self.assertEqual(result[0]["abstract"], "Remote evidence")
        self.assertEqual(result[0]["arxiv_id"], "1")
        response.raise_for_status.assert_called_once()


if __name__ == "__main__":
    unittest.main()
