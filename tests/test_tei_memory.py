import tempfile
import unittest
from pathlib import Path

from memory.tei_store import TeiAgentMemory


class TeiAgentMemoryTest(unittest.TestCase):
    def test_persists_orientation_and_deduplicates_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tei"
            memory = TeiAgentMemory(root)
            prior = memory.sync_prior_research(
                [{"path": "/reports/a.md", "sha256": "a" * 64}],
                [{"path": "/receipts/a.json", "sha256": "b" * 64}],
                [{"family": "old knob", "result": "+1%", "status": "measured"}],
            )
            self.assertEqual(prior["schema"], "frankenstein-tei-prior-research-v1")

            synthesis = {
                "research_candidates": [{"family": "student", "mechanism": "remove layers"}],
                "later_candidates": [{"family": "writer tweak", "reason_not_now": "small"}],
                "experiment_queue": [{"family": "student"}],
            }
            self.assertEqual(memory.record_synthesis(synthesis, source_cycle="bootstrap"), 2)
            self.assertEqual(memory.record_synthesis(synthesis, source_cycle="repeat"), 0)

            feedback = {"experiment_id": "exp-1", "family": "student", "speedup": 1.8}
            self.assertEqual(memory.ingest_experiment_feedback([feedback]), 1)
            self.assertEqual(memory.ingest_experiment_feedback([feedback]), 0)

            memory.record_cycle({
                "cycle": 1,
                "research_questions": ["why only 1.8x?"],
                "fresh_evidence_count": 4,
                "retrieval_errors": [],
                "synthesis": synthesis,
                "experiment_queue": synthesis["experiment_queue"],
                "gate_decisions": [{"family": "student", "decision": "paid_queue"}],
            }, run_id="run-1")

            orientation = TeiAgentMemory(root).orientation()
            self.assertEqual(orientation["prior_research"]["document_count"], 1)
            self.assertEqual(orientation["prior_research"]["receipt_count"], 1)
            self.assertEqual(orientation["counts"]["hypotheses"], 2)
            self.assertEqual(orientation["counts"]["experiments"], 1)
            self.assertEqual(orientation["counts"]["iterations"], 1)
            self.assertGreaterEqual(orientation["counts"]["compiled_truth"], 3)
            self.assertEqual(orientation["search_strategies"][-1]["queries"], ["why only 1.8x?"])


if __name__ == "__main__":
    unittest.main()
