from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping
from uuid import uuid4


JSONDict = Dict[str, Any]


class ResearchMemory:
    def __init__(self, root_dir: str | Path = "research_memory") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.hypotheses_path = self.root_dir / "hypotheses.jsonl"
        self.experiments_path = self.root_dir / "experiments.jsonl"
        self.rejected_ideas_path = self.root_dir / "rejected_ideas.jsonl"
        self.iterations_path = self.root_dir / "iterations.jsonl"
        for path in (
            self.hypotheses_path,
            self.experiments_path,
            self.rejected_ideas_path,
            self.iterations_path,
        ):
            path.touch(exist_ok=True)

    def load_state(self) -> JSONDict:
        hypotheses = self.list_hypotheses()
        experiments = self.list_experiments()
        rejected_ideas = self.list_rejected_ideas()
        iterations = self.list_iterations()
        return {
            "active_hypothesis": self.get_active_hypothesis(),
            "hypotheses": hypotheses,
            "experiments": experiments,
            "rejected_ideas": rejected_ideas,
            "iterations": iterations,
        }

    def list_hypotheses(self) -> List[JSONDict]:
        return self._read_jsonl(self.hypotheses_path)

    def list_experiments(self) -> List[JSONDict]:
        return self._read_jsonl(self.experiments_path)

    def list_rejected_ideas(self) -> List[JSONDict]:
        return self._read_jsonl(self.rejected_ideas_path)

    def list_iterations(self) -> List[JSONDict]:
        return self._read_jsonl(self.iterations_path)

    def get_active_hypothesis(self) -> JSONDict | None:
        latest = self._latest_hypothesis_records()
        active = [record for record in latest if record.get("status") == "active"]
        if not active:
            return None
        active.sort(key=lambda item: (item.get("updated_at", ""), item.get("created_at", "")))
        return active[-1]

    def get_hypothesis(self, hypothesis_id: str) -> JSONDict | None:
        for record in reversed(self.list_hypotheses()):
            if record.get("hypothesis_id") == hypothesis_id:
                return record
        return None

    def save_hypothesis(self, hypothesis: Mapping[str, Any], status: str = "active") -> JSONDict:
        record = deepcopy(dict(hypothesis))
        hypothesis_id = str(record.get("hypothesis_id") or uuid4())
        now = _utcnow()
        record["hypothesis_id"] = hypothesis_id
        record["status"] = status
        record.setdefault("version", 1)
        record.setdefault("created_at", now)
        record["updated_at"] = now
        self._append_jsonl(self.hypotheses_path, record)
        return record

    def replace_active_hypothesis(
        self,
        hypothesis: Mapping[str, Any],
        previous_status: str = "improved",
    ) -> JSONDict:
        active = self.get_active_hypothesis()
        if active is not None:
            self.update_hypothesis(
                active["hypothesis_id"],
                {"status": previous_status},
            )
        return self.save_hypothesis(hypothesis, status="active")

    def update_hypothesis(self, hypothesis_id: str, updates: Mapping[str, Any]) -> JSONDict:
        hypotheses = self.list_hypotheses()
        updated: JSONDict | None = None
        for index in range(len(hypotheses) - 1, -1, -1):
            if hypotheses[index].get("hypothesis_id") != hypothesis_id:
                continue
            record = deepcopy(hypotheses[index])
            record.update(deepcopy(dict(updates)))
            record["updated_at"] = _utcnow()
            hypotheses[index] = record
            updated = record
            break
        if updated is None:
            raise KeyError(f"Unknown hypothesis_id: {hypothesis_id}")
        self._write_jsonl(self.hypotheses_path, hypotheses)
        return updated

    def mark_hypothesis_rejected(
        self,
        hypothesis_id: str,
        reason: str,
        evidence: Mapping[str, Any] | None = None,
    ) -> JSONDict:
        hypothesis = self.update_hypothesis(
            hypothesis_id,
            {
                "status": "rejected",
                "rejection_reason": reason,
                "rejected_at": _utcnow(),
            },
        )
        self.record_rejected_idea(
            {
                "hypothesis_id": hypothesis_id,
                "name": hypothesis.get("name"),
                "title": hypothesis.get("title"),
                "why_rejected": reason,
                "evidence": deepcopy(dict(evidence or {})),
                "recorded_at": _utcnow(),
            }
        )
        return hypothesis

    def record_experiment(self, experiment: Mapping[str, Any]) -> JSONDict:
        record = deepcopy(dict(experiment))
        record.setdefault("experiment_id", str(uuid4()))
        record.setdefault("created_at", _utcnow())
        self._append_jsonl(self.experiments_path, record)
        return record

    def record_rejected_idea(self, rejected_idea: Mapping[str, Any]) -> JSONDict:
        record = deepcopy(dict(rejected_idea))
        record.setdefault("rejected_idea_id", str(uuid4()))
        record.setdefault("recorded_at", _utcnow())
        self._append_jsonl(self.rejected_ideas_path, record)
        return record

    def record_iteration(self, iteration: Mapping[str, Any]) -> JSONDict:
        record = deepcopy(dict(iteration))
        record.setdefault("iteration_id", str(uuid4()))
        record.setdefault("created_at", _utcnow())
        self._append_jsonl(self.iterations_path, record)
        return record

    def latest_experiments_for_hypothesis(self, hypothesis_id: str) -> List[JSONDict]:
        experiments = [
            item
            for item in self.list_experiments()
            if item.get("hypothesis_id") == hypothesis_id
        ]
        experiments.sort(key=lambda item: item.get("created_at", ""))
        return experiments

    def seen_rejection_labels(self) -> List[str]:
        values: List[str] = []
        for item in self.list_rejected_ideas():
            for candidate in (item.get("name"), item.get("title"), item.get("why_rejected")):
                if candidate:
                    values.append(str(candidate).lower())
        return values

    def _latest_hypothesis_records(self) -> List[JSONDict]:
        latest: Dict[str, JSONDict] = {}
        for record in self.list_hypotheses():
            hypothesis_id = str(record.get("hypothesis_id", ""))
            if not hypothesis_id:
                continue
            previous = latest.get(hypothesis_id)
            if previous is None or (
                (record.get("updated_at", ""), record.get("created_at", ""))
                >= (previous.get("updated_at", ""), previous.get("created_at", ""))
            ):
                latest[hypothesis_id] = record
        return list(latest.values())

    @staticmethod
    def _read_jsonl(path: Path) -> List[JSONDict]:
        records: List[JSONDict] = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
        return records

    @staticmethod
    def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    @staticmethod
    def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()
