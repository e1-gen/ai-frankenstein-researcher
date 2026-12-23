import json
import tempfile
import unittest
from pathlib import Path

from run_tei import (
    _atomic_write, _build_experiment_queue, _build_prompt, _load_cached_evidence,
    _load_experiment_feedback, _merge_evidence, _parse_json,
    _questions_from_discovery, _read_history,
)
from profiles import tei


class TeiProfileTest(unittest.TestCase):
    def test_prompt_preserves_later_candidates_and_demands_material_gain(self):
        prompt = _build_prompt("measured history", [{
            "arxiv_id": "1", "title": "Paper", "score": 0.9,
            "abstract": "Evidence", "research_axis": "distillation",
        }])
        self.assertIn("later_candidates", prompt)
        self.assertIn("Amdahl", prompt)
        self.assertIn(">= 2.0x", prompt)
        self.assertIn("[10.0, 20.0]", prompt)
        self.assertIn("primary full papers", prompt)
        self.assertIn("living record", prompt)
        self.assertIn("No proposed first experiment may be a full overnight", prompt)

    def test_prompt_receives_persistent_orientation_and_profile_forbids_implicit_gpu(self):
        prompt = _build_prompt(
            "measured history",
            [],
            memory_orientation={"counts": {"hypotheses": 12}, "marker": "durable-memory"},
        )
        self.assertIn("durable-memory", prompt)
        self.assertTrue(any("explicit current Igor authorization" in item for item in tei.BASELINE["constraints"]))
        self.assertIn("never launch GPU work", tei.SYSTEM_PROMPT)

    def test_parse_requires_output_buckets(self):
        payload = {
            "thesis": "t", "research_candidates": [], "portfolios": [], "later_candidates": [],
            "already_tested": [], "recommended_research_action": "a", "open_research_questions": [],
        }
        self.assertEqual(_parse_json(json.dumps(payload)), payload)
        with self.assertRaises(ValueError):
            _parse_json('{"thesis":"t"}')

    def test_atomic_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            _atomic_write(path, {"ok": True})
            self.assertEqual(json.loads(path.read_text()), {"ok": True})

    def test_deterministic_gate_counts_any_measured_gain_per_owner_word(self):
        # Owner word 25.10: any measured improvement counts; the conservative
        # floor is advisory, never a rejection reason.
        synthesis = {
            "thesis": "t",
            "research_candidates": [{
                "family": "small tweak", "speedup_range": {"conservative": 1.2},
                "first_test": {"budget_minutes": 3},
                "evidence": [{"paper_id": "1"}],
            }],
            "portfolios": [], "later_candidates": [], "already_tested": [],
            "recommended_research_action": "a", "open_research_questions": [],
        }
        queue, decisions = _build_experiment_queue(synthesis, [{"arxiv_id": "1"}])
        self.assertEqual(len(queue), 1)
        self.assertEqual(synthesis["research_candidates"][0]["family"], "small tweak")
        self.assertEqual(decisions[0]["decision"], "paid_queue")

    def test_discovery_extends_seeds_without_duplicates(self):
        questions = _questions_from_discovery({
            "questions": [{"question": "new axis"}, {"question": "new axis"}],
            "cross_domain_analogies": [{"search_query": "analogy axis"}],
            "next_cycle_seeds": ["follow-up axis"],
        })
        self.assertIn("new axis", questions)
        self.assertIn("analogy axis", questions)
        self.assertIn("follow-up axis", questions)
        self.assertEqual(questions.count("new axis"), 1)

        resumed = _questions_from_discovery(
            {"questions": [{"question": "new axis"}, {"question": "second pass"}]},
            include_seeds=False,
            seen={"new axis"},
        )
        self.assertEqual(resumed, ["second pass"])

    def test_cached_compact_evidence_is_normalized_and_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            path.write_text(json.dumps({"evidence": [{"id": "arxiv:1", "score": 0.7}]}))
            cached = _load_cached_evidence(path)
            merged = _merge_evidence(cached, [{"arxiv_id": "arxiv:1", "score": 0.9}])
            self.assertEqual(cached[0]["arxiv_id"], "arxiv:1")
            self.assertEqual(len(merged), 1)
            self.assertEqual(merged[0]["score"], 0.9)

    def test_prior_research_loads_tei_and_mybase_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tei_root = root / "tei"
            mybase_root = root / "mybase"
            (tei_root / "docs").mkdir(parents=True)
            (mybase_root / "docs").mkdir(parents=True)
            (tei_root / "docs" / "TEI_NATIVE_V5_RESULTS.md").write_text("native result")
            (mybase_root / "docs" / "H100_TEI_FORK_BENCHMARKS.md").write_text("older benchmark")

            history, provenance = _read_history(tei_root, mybase_root)

            self.assertIn("native result", history)
            self.assertIn("older benchmark", history)
            self.assertEqual({item["source"] for item in provenance}, {"tei_fork", "mybase"})
            self.assertTrue(all(len(item["sha256"]) == 64 for item in provenance))

    def test_experiment_feedback_accepts_json_and_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one = root / "one.json"
            two = root / "two.jsonl"
            one.write_text(json.dumps({"experiment_id": "a", "speedup": 1.4}))
            two.write_text(json.dumps({"experiment_id": "b"}) + "\n" + json.dumps({"experiment_id": "c"}) + "\n")

            records = _load_experiment_feedback([one, two])

            self.assertEqual([item["experiment_id"] for item in records], ["a", "b", "c"])
            self.assertTrue(all("source_path" in item for item in records))


if __name__ == "__main__":
    unittest.main()
