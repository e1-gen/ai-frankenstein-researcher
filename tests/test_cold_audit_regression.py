"""Cold-audit regression checks: CLI help, hygiene, and repaired edge cases."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPTS = (
    "arxiv_tools.py",
    "generate_ideas.py",
    "idea_generator.py",
    "iterate.py",
    "perform_review.py",
    "research_only.py",
    "run_pico.py",
    "run_tei.py",
    "seed_memory.py",
    "tools/param_calc.py",
)


class ColdAuditCliTest(unittest.TestCase):
    def test_every_root_cli_has_working_help_without_keys_or_artifacts(self):
        clean_env = {
            key: value for key, value in os.environ.items()
            if key not in {
                "GROK_API_KEY", "OPENROUTER_API_KEY", "PICO_API_KEY",
                "PYTHONPATH", "BACKEND", "FRANKENSTEIN_MEMORY",
            }
        }
        for script in CLI_SCRIPTS:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as cwd:
                result = subprocess.run(
                    [sys.executable, str(REPO_ROOT / script), "--help"],
                    cwd=cwd,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(0, result.returncode, result.stderr[-1000:])
                self.assertIn("usage:", (result.stdout + result.stderr).lower())
                self.assertNotIn("traceback", (result.stdout + result.stderr).lower())
                if script == "run_pico.py":
                    self.assertFalse((Path(cwd) / "research_memory").exists())


class RepositoryHygieneTest(unittest.TestCase):
    ALLOWED_IPS = {"127.0.0.1"}

    def _files(self):
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in {".git", "__pycache__", ".pytest_cache", "research_memory"} for part in path.parts):
                continue
            if path == Path(__file__).resolve():
                continue
            yield path

    def test_no_forbidden_public_markers(self):
        forbidden = [
            "scr" + "ape",
            "/home/" + "dev",
            "~/.sec" + "rets",
            "I" + "gor",
            "owner " + "word",
            "gpu-" + "host",
            "TEI-" + "10",
            "cap" + "tcha",
            "sci-" + "hub",
            "lib" + "gen",
        ]
        for path in self._files():
            if path.suffix not in {".py", ".md", ".txt", ".toml", ".cfg"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            lowered = text.lower()
            for marker in forbidden:
                with self.subTest(path=path.relative_to(REPO_ROOT), marker=marker):
                    self.assertNotIn(marker.lower(), lowered)
            for ip in re.findall(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", text):
                if ip not in self.ALLOWED_IPS:
                    self.fail(f"unexpected IPv4 {ip} in {path.relative_to(REPO_ROOT)}")

    def test_requested_public_fixes_are_present(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("2.66M+", readme)
        self.assertIn("up to ~144", readme)
        self.assertIn("6 queries", readme)
        self.assertTrue((REPO_ROOT / "pyproject.toml").is_file())
        self.assertIn('pythonpath = ["."]', (REPO_ROOT / "pyproject.toml").read_text())

        import run_pico

        captured = {}

        def fake_llm(messages, **_kwargs):
            captured["prompt"] = messages[0]["content"]
            return "{}"

        with mock.patch.object(run_pico, "llm_call", fake_llm):
            run_pico.research_data_requirements("momentum hypothesis", [])
        self.assertIn("official API / open dataset", captured["prompt"])
        self.assertNotIn("scr" + "ape", captured["prompt"].lower())


class AuditBugRegressionTest(unittest.TestCase):
    def test_run_cross_synthesis_uses_builtin_llm_transport(self):
        import research_only as ro

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            with (
                mock.patch.object(ro, "LOG_FILE", str(Path(directory) / "run.log")),
                mock.patch.dict(os.environ, {"MYBASE_SEARCH_URL": "http://127.0.0.1:1/search"}),
                mock.patch.object(ro, "_llm_post", return_value='{"ok": true}') as llm_post,
                mock.patch("urllib.request.urlopen", side_effect=OSError("offline")),
                mock.patch.object(ro.time, "sleep", return_value=None),
            ):
                ro.run_cross_synthesis([], str(output))
            llm_post.assert_called_once()
            self.assertEqual({"ok": True}, json.loads(Path(directory, "results_synthesis.json").read_text()))

    def test_iterate_prepares_a_real_local_contract_without_missing_import(self):
        import iterate
        from memory.store import ResearchMemory

        with tempfile.TemporaryDirectory() as directory:
            memory = ResearchMemory(Path(directory) / "memory")
            hypothesis = {
                "hypothesis_id": "hyp-1",
                "name": "demo-hypothesis",
                "summary": "Demo summary",
            }
            plan = {
                "title": "Demo plan",
                "kind": "fresh_hypothesis_experiment",
                "config": {
                    "command": "manual: run probe",
                    "inputs": ["dataset"],
                    "budget_cu": 1.5,
                    "stop_condition": "stop after 10 minutes",
                },
                "rationale": ["because"],
            }
            args = SimpleNamespace(colab_contracts_dir=Path(directory) / "contracts")
            record = iterate._run_remote_experiment(memory, None, hypothesis, plan, args)

            self.assertEqual("prepared_awaiting_manual_authorization", record["status"])
            contract_dir = Path(record["contract_dir"])
            for name in ("manifest.json", "gate.log", "summary.json"):
                self.assertTrue((contract_dir / name).is_file(), name)
            manifest = json.loads((contract_dir / "manifest.json").read_text())
            self.assertEqual("awaiting_manual_authorization", manifest["launch_status"])
            self.assertTrue(manifest["teardown"]["required"])
            self.assertTrue(manifest["teardown"]["steps"])

    def test_tei_ledger_dry_run_claim_reserves_nothing(self):
        from memory.tei_ledger import BudgetPolicy, CuLedger, ExperimentQueueLedger

        policy = BudgetPolicy(per_experiment_limit_cu=4.0, manual_trigger_required=True)
        with tempfile.TemporaryDirectory() as directory:
            queue = ExperimentQueueLedger(Path(directory) / "queue.jsonl")
            cu = CuLedger(Path(directory) / "cu.jsonl")
            candidate = _valid_candidate()
            proposed = queue.propose([candidate], source_cycle="test", dry_run=True)
            queue.claim(
                proposed[0]["queue_id"],
                runner="tester",
                budget_cu=1.0,
                policy=policy,
                manual_trigger=True,
                cu_ledger=cu,
                dry_run=True,
            )
            self.assertEqual(0.0, cu.outstanding_cu())
            self.assertEqual(0.0, cu.spent_cu())

    def test_tei_ledger_expired_reclaim_refunds_previous_reservation(self):
        from memory.tei_ledger import BudgetPolicy, CuLedger, ExperimentQueueLedger

        policy = BudgetPolicy(per_experiment_limit_cu=4.0, manual_trigger_required=True)
        with tempfile.TemporaryDirectory() as directory:
            queue = ExperimentQueueLedger(Path(directory) / "queue.jsonl")
            cu = CuLedger(Path(directory) / "cu.jsonl")
            proposed = queue.propose([_valid_candidate()], source_cycle="test")
            queue_id = proposed[0]["queue_id"]
            queue.claim(
                queue_id, runner="first", budget_cu=1.0, policy=policy,
                manual_trigger=True, cu_ledger=cu, ttl_minutes=-1,
            )
            queue.claim(
                queue_id, runner="second", budget_cu=1.0, policy=policy,
                manual_trigger=True, cu_ledger=cu, ttl_minutes=180,
            )
            self.assertAlmostEqual(1.0, cu.outstanding_cu())
            events = cu.events()
            self.assertEqual("refund", events[1]["event"])

    def test_catalog_handles_null_absent_fields(self):
        from retrieval.catalog import MyBaseCatalog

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
                ("arxiv:null", "arxiv", None, "Title", None, None, None, None, "9", None),
            )
            db.commit()
            db.close()
            result = MyBaseCatalog(path).hydrate([
                {"payload": {"document_id": "arxiv:null"}, "score": 0.5},
            ])
            self.assertEqual("", result[0]["abstract"])
            self.assertEqual([], result[0]["authors"])
            self.assertEqual([], result[0]["categories"])

    def test_run_tei_rejects_non_object_json_payloads(self):
        from run_tei import _parse_discovery, _parse_json

        for raw in ("null", "[]", "123"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _parse_json(raw)
        with self.assertRaises(ValueError):
            _parse_discovery("null")

    def test_seed_memory_fallback_has_no_missing_local_sources(self):
        from memory.store import ResearchMemory
        from seed_memory import seed_memory

        with tempfile.TemporaryDirectory() as directory:
            report = seed_memory(REPO_ROOT, ResearchMemory(Path(directory) / "memory"))
            for hypothesis in report["imported_hypotheses"]:
                self.assertNotIn("auto_researcher", hypothesis["source"])
                self.assertNotIn("WORKLOG", hypothesis["source"])

    def test_perform_review_fewshot_guard_skips_missing_assets(self):
        import perform_review

        text = perform_review.get_review_fewshot_examples(1)
        self.assertIn("sample reviews", text)


def _valid_candidate():
    return {
        "family": "student-distillation",
        "mechanism": "replace encoder with smaller student",
        "claim": {
            "text": "student halves encoder latency",
            "testable_prediction": "2x wall speedup on fixed corpus",
            "metric": "useful_tokens_per_second",
        },
        "compatibility": "reembed_new_model",
        "expected_speedup": {"conservative": 1.9, "expected": 2.1, "upper": 2.5},
        "first_test": {"scope": "100k gate", "budget_cu": 1.0},
        "stop_condition": "stop if quality gate fails",
        "quality_risk": "recall drop",
        "evidence": [{"paper_id": "arxiv:1", "supported_claim": "distilled encoders are faster"}],
    }


if __name__ == "__main__":
    unittest.main()
