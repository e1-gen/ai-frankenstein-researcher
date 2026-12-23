"""Persistent, TEI-scoped research memory for the Frankenstein agent."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from memory.store import ResearchMemory


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return result[:96] or "unnamed"


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class TeiAgentMemory:
    """Namespaced memory plus compact orientation for TEI research cycles."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.store = ResearchMemory(self.root_dir)
        self.knowledge_dir = self.root_dir / "knowledge"
        self.skills_dir = self.root_dir / "skills"
        self.prior_path = self.root_dir / "prior_research.json"
        self.meta_path = self.root_dir / "meta_learning.jsonl"
        self.search_skills_path = self.skills_dir / "search_strategies.jsonl"
        self.review_skills_path = self.skills_dir / "review_heuristics.jsonl"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.meta_path, self.search_skills_path, self.review_skills_path):
            path.touch(exist_ok=True)

    def sync_prior_research(
        self,
        documents: list[dict[str, Any]],
        receipts: list[dict[str, Any]],
        already_tested: list[dict[str, Any]],
    ) -> dict[str, Any]:
        identity = {
            "document_sha256": [item.get("sha256") for item in documents],
            "receipt_sha256": [item.get("sha256") for item in receipts],
            "already_tested": already_tested,
        }
        digest = _canonical_digest(identity)
        current = self._read_json(self.prior_path)
        changed = current.get("digest") != digest
        if changed:
            current = {
                "schema": "frankenstein-tei-prior-research-v1",
                "updated_at": _utcnow(),
                "digest": digest,
                "documents": documents,
                "machine_readable_receipts": receipts,
                "already_tested": already_tested,
            }
            _atomic_json(self.prior_path, current)
        for result in already_tested:
            family = str(result.get("family", "prior result"))
            if changed or not (self.knowledge_dir / f"{_slug(family)}.md").is_file():
                self._update_knowledge(
                    family=family,
                    truth={"kind": "measured_prior_result", **result},
                    source="prior_research",
                )
        return current

    def ingest_experiment_feedback(self, records: Iterable[Mapping[str, Any]]) -> int:
        existing = {
            str(item.get("experiment_id") or item.get("memory_digest"))
            for item in self.store.list_experiments()
        }
        added = 0
        for value in records:
            record = dict(value)
            digest = _canonical_digest(record)
            experiment_id = str(record.get("experiment_id") or f"tei-exp-{digest[:16]}")
            if experiment_id in existing or digest in existing:
                continue
            record.update({
                "experiment_id": experiment_id,
                "memory_digest": digest,
                "domain": "tei_embedding_speedup",
                "status": record.get("status", "completed"),
            })
            self.store.record_experiment(record)
            existing.update((experiment_id, digest))
            family = str(record.get("family") or record.get("hypothesis_family") or "experiment_feedback")
            self._update_knowledge(family, {"kind": "experiment", **record}, source=experiment_id)
            added += 1
        return added

    def record_synthesis(
        self,
        synthesis: Mapping[str, Any] | None,
        *,
        source_cycle: str,
        bootstrap: bool = False,
    ) -> int:
        if not synthesis:
            return 0
        queued = {str(item.get("family", "")) for item in synthesis.get("experiment_queue", [])}
        candidates: list[tuple[Mapping[str, Any], str]] = [
            (item, "ready_for_authorization" if str(item.get("family", "")) in queued else "researched")
            for item in synthesis.get("research_candidates", [])
        ]
        candidates.extend((item, "deferred") for item in synthesis.get("later_candidates", []))
        written = 0
        for candidate, status in candidates:
            family = str(candidate.get("family") or "unnamed")
            hypothesis_id = f"tei-{_canonical_digest({'family': family})[:16]}"
            content_digest = _canonical_digest({"candidate": candidate, "status": status})
            previous = self.store.get_hypothesis(hypothesis_id)
            if previous and previous.get("content_digest") == content_digest:
                continue
            version = int((previous or {}).get("version", 0)) + 1
            record = {
                "hypothesis_id": hypothesis_id,
                "domain": "tei_embedding_speedup",
                "name": family,
                "family": family,
                "candidate": dict(candidate),
                "content_digest": content_digest,
                "source_cycle": source_cycle,
                "bootstrap": bootstrap,
                "version": version,
            }
            self.store.save_hypothesis(record, status=status)
            self._update_knowledge(
                family,
                {"kind": "hypothesis", "status": status, "candidate": dict(candidate)},
                source=source_cycle,
            )
            written += 1
        return written

    def record_cycle(self, cycle: Mapping[str, Any], *, run_id: str) -> dict[str, Any]:
        cycle_number = int(cycle.get("cycle", 0))
        cycle_id = f"{run_id}:cycle-{cycle_number}"
        synthesis = dict(cycle.get("synthesis") or {})
        synthesis["experiment_queue"] = list(cycle.get("experiment_queue") or [])
        hypotheses_written = self.record_synthesis(synthesis, source_cycle=cycle_id)
        iteration = self.store.record_iteration({
            "domain": "tei_embedding_speedup",
            "run_id": run_id,
            "cycle": cycle_number,
            "research_questions": list(cycle.get("research_questions") or []),
            "fresh_evidence_count": int(cycle.get("fresh_evidence_count", 0)),
            "retrieval_errors": list(cycle.get("retrieval_errors") or []),
            "gate_decisions": list(cycle.get("gate_decisions") or []),
            "open_research_questions": list(synthesis.get("open_research_questions") or []),
            "recommended_research_action": synthesis.get("recommended_research_action"),
            "hypotheses_written": hypotheses_written,
        })
        self._append_unique(self.search_skills_path, {
            "skill_id": _canonical_digest({
                "questions": cycle.get("research_questions", []),
                "fresh_evidence_count": cycle.get("fresh_evidence_count", 0),
            }),
            "recorded_at": _utcnow(),
            "run_id": run_id,
            "cycle": cycle_number,
            "queries": list(cycle.get("research_questions") or []),
            "fresh_evidence_count": int(cycle.get("fresh_evidence_count", 0)),
            "error_count": len(cycle.get("retrieval_errors") or []),
        }, key="skill_id")
        self._append_unique(self.review_skills_path, {
            "heuristic_id": _canonical_digest(cycle.get("gate_decisions") or []),
            "recorded_at": _utcnow(),
            "run_id": run_id,
            "cycle": cycle_number,
            "gate_decisions": list(cycle.get("gate_decisions") or []),
        }, key="heuristic_id")
        for portfolio in synthesis.get("portfolios", []):
            self._append_unique(self.meta_path, {
                "pattern_id": _canonical_digest(portfolio),
                "recorded_at": _utcnow(),
                "run_id": run_id,
                "kind": "cross_mechanism_portfolio",
                "portfolio": portfolio,
            }, key="pattern_id")
        return iteration

    def orientation(self) -> dict[str, Any]:
        state = self.store.load_state()
        latest: dict[str, dict[str, Any]] = {}
        for item in state["hypotheses"]:
            hypothesis_id = str(item.get("hypothesis_id", ""))
            if hypothesis_id:
                latest[hypothesis_id] = item
        knowledge = []
        for path in sorted(self.knowledge_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            compiled = text.split("## Timeline", 1)[0].strip()
            knowledge.append({"path": str(path), "compiled_truth": compiled[:2400]})
        prior = self._read_json(self.prior_path)
        return {
            "counts": {
                "hypotheses": len(latest),
                "experiments": len(state["experiments"]),
                "iterations": len(state["iterations"]),
                "compiled_truth": len(knowledge),
            },
            "prior_research": {
                "digest": prior.get("digest"),
                "document_count": len(prior.get("documents", [])),
                "receipt_count": len(prior.get("machine_readable_receipts", [])),
                "already_tested": prior.get("already_tested", []),
            },
            "hypotheses": list(latest.values())[-40:],
            "recent_experiments": state["experiments"][-30:],
            "recent_iterations": state["iterations"][-20:],
            "search_strategies": self._read_jsonl(self.search_skills_path)[-20:],
            "review_heuristics": self._read_jsonl(self.review_skills_path)[-20:],
            "meta_learning": self._read_jsonl(self.meta_path)[-20:],
            "compiled_truth": knowledge[-40:],
        }

    def consolidate(self) -> dict[str, Any]:
        """Stats-only dream consolidation for the TEI namespace.

        Rewriting compiled truth with an LLM is deliberately deferred: the
        TEI-10 delivery is code-only and must not make paid model calls. The
        deferral is recorded in ``meta_learning.jsonl`` so it is not mistaken
        for a completed consolidation.
        """

        stats: dict[str, Any] = {
            "timestamp": _utcnow(),
            "kind": "dream_consolidation",
            "knowledge_files": 0,
            "stale_files": [],
            "timeline_entries": {},
            "llm_rewrite": "deferred_no_paid_llm",
            "deferral_reason": "TEI-10 is code-only; paid LLM calls are disabled",
        }
        for path in sorted(self.knowledge_dir.glob("*.md")):
            stats["knowledge_files"] += 1
            text = path.read_text(encoding="utf-8")
            technique = path.stem.replace("_", " ")
            entries = text.count("\n- 20")
            stats["timeline_entries"][technique] = entries
            if "No compiled truth yet" in text or entries >= 3:
                stats["stale_files"].append(str(path))
        stats["stale_count"] = len(stats["stale_files"])
        self._append_unique(
            self.meta_path,
            {
                "pattern_id": _canonical_digest(stats),
                "recorded_at": stats["timestamp"],
                "run_id": "consolidate",
                **stats,
            },
            key="pattern_id",
        )
        return stats

    def _update_knowledge(self, family: str, truth: Mapping[str, Any], source: str) -> None:
        path = self.knowledge_dir / f"{_slug(family)}.md"
        fingerprint = _canonical_digest(truth)
        old = path.read_text(encoding="utf-8") if path.is_file() else ""
        timeline = old.split("## Timeline", 1)[1].strip() if "## Timeline" in old else ""
        marker = f"fingerprint={fingerprint}"
        if marker not in timeline:
            summary = json.dumps(truth, ensure_ascii=False, sort_keys=True)[:800]
            entry = f"- {_utcnow()} | source={source} | {marker} | {summary}"
            timeline = f"{timeline}\n{entry}".strip()
        compiled = json.dumps(truth, ensure_ascii=False, indent=2, sort_keys=True)
        content = f"# {family}\n\n## Compiled Truth\n\n```json\n{compiled}\n```\n\n## Timeline\n\n{timeline}\n"
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _append_unique(self, path: Path, record: Mapping[str, Any], *, key: str) -> None:
        value = str(record.get(key, ""))
        if value and any(str(item.get(key, "")) == value for item in self._read_jsonl(path)):
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n")
