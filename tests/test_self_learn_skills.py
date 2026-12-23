import tempfile
import unittest
from pathlib import Path

from memory import self_learn
from memory.tei_store import TeiAgentMemory


class SearchSkillBugTest(unittest.TestCase):
    def test_legacy_query_bundle_is_accepted(self):
        skill = self_learn._extract_search_skill({
            "submission": "legacy-run",
            "query_bundle": ["query one", "query two"],
            "focused_papers": [{"title": "a", "abstract": "long enough abstract"}],
            "search_hops": 2,
        })
        self.assertIsNotNone(skill)
        self.assertEqual(["query one", "query two"], skill["queries"])

    def test_search_queries_still_works(self):
        skill = self_learn._extract_search_skill({
            "submission": "new-run",
            "search_queries": ["query three"],
            "focused_papers": [{"title": "a", "abstract": "long enough abstract"}],
            "search_hops": 1,
        })
        self.assertEqual(["query three"], skill["queries"])


class DreamConsolidationTest(unittest.TestCase):
    def test_consolidation_records_explicit_llm_deferral(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = TeiAgentMemory(Path(directory) / "tei")
            memory._update_knowledge("student", {"kind": "hypothesis", "status": "proposed"}, "test")
            stats = memory.consolidate()
            self.assertEqual("deferred_no_paid_llm", stats["llm_rewrite"])
            self.assertEqual(1, stats["knowledge_files"])
            records = memory._read_jsonl(memory.meta_path)
            self.assertTrue(any(record.get("kind") == "dream_consolidation" for record in records))
            self.assertTrue(any(
                record.get("llm_rewrite") == "deferred_no_paid_llm" for record in records
            ))


if __name__ == "__main__":
    unittest.main()
