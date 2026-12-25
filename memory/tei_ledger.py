"""Persistent TEI experiment queue and CU budget ledger.

The queue is an append-only JSONL ledger. Every line is a complete snapshot of
one queue item, so ``revision`` is monotonic and the current state is the last
record for a ``queue_id``. ``claim`` is the falsifiable research claim carried
by the item; ``lease`` is the execution ownership record.

The CU ledger is deliberately structural. It can reserve, settle and refund
compute units, and it can enforce a per-experiment cap, a nightly cap and a
stop-loss, but it never starts or pays for a GPU session by itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_UNSET = object()

QUEUE_SCHEMA = "tei-experiment-ledger-v1"
CU_SCHEMA = "tei-cu-ledger-v1"
ACTIVE_STATUSES = ("proposed", "approved", "claimed")
TERMINAL_STATUSES = ("completed", "failed", "rejected", "deferred")
ALL_STATUSES = ACTIVE_STATUSES + TERMINAL_STATUSES

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with", "via",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _tokens(value: Any) -> set[str]:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return {
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def _similarity(left: Any, right: Any) -> float:
    left_tokens, right_tokens = _tokens(left), _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


class QueueError(RuntimeError):
    """Raised when a queue transition is invalid or blocked."""

    def __init__(self, message: str, reasons: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.reasons = list(reasons or [])


@dataclass(frozen=True)
class BudgetPolicy:
    """Owner-controlled CU policy.

    ``nightly_limit_cu=None`` and ``autonomous_enabled=False`` are the safe
    defaults: only a manual trigger can claim a job, and no nightly cap is
    invented before the owner supplies one.
    """

    per_experiment_limit_cu: float = 4.0
    stop_loss_cu: float | None = None
    nightly_limit_cu: float | None = None
    manual_trigger_required: bool = True
    autonomous_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_experiment_limit_cu": self.per_experiment_limit_cu,
            "stop_loss_cu": self.stop_loss_cu,
            "nightly_limit_cu": self.nightly_limit_cu,
            "manual_trigger_required": self.manual_trigger_required,
            "autonomous_enabled": self.autonomous_enabled,
        }

    def check_claim(
        self,
        budget_cu: float,
        cu_ledger: CuLedger | None = None,
        *,
        manual_trigger: bool = False,
        dry_run: bool = False,
    ) -> list[str]:
        reasons: list[str] = []
        try:
            budget = float(budget_cu)
        except (TypeError, ValueError):
            return ["budget_cu must be numeric"]
        if budget < 0:
            return ["budget_cu cannot be negative"]
        if not dry_run and budget <= 0:
            reasons.append("budget_cu must be positive for a real claim")
        if self.manual_trigger_required and not manual_trigger:
            reasons.append("manual trigger required; autonomous/nightly execution is not authorized")
        if self.autonomous_enabled and self.nightly_limit_cu is None:
            reasons.append("autonomous execution requires an owner-supplied nightly CU limit")
        if budget > self.per_experiment_limit_cu:
            reasons.append(
                f"budget {budget:g} CU exceeds the per-experiment cap {self.per_experiment_limit_cu:g} CU"
            )
        if cu_ledger is not None:
            spent = cu_ledger.spent_cu()
            if self.stop_loss_cu is not None and spent + budget > self.stop_loss_cu:
                reasons.append(
                    f"stop-loss: spent {spent:g} + claim {budget:g} CU exceeds "
                    f"the stop-loss {self.stop_loss_cu:g} CU"
                )
            if self.nightly_limit_cu is not None:
                today = cu_ledger.spent_today_cu()
                if today + budget > self.nightly_limit_cu:
                    reasons.append(
                        f"nightly limit: spent {today:g} + claim {budget:g} CU exceeds "
                        f"the nightly limit {self.nightly_limit_cu:g} CU"
                    )
        return reasons


class CuLedger:
    """Append-only compute-unit ledger with reservations and settlements."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        value = dict(record)
        value.setdefault("schema", CU_SCHEMA)
        value.setdefault("at", utcnow())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return value

    def events(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        values: list[dict[str, Any]] = []
        for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise QueueError(f"invalid CU ledger JSON at line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise QueueError(f"CU ledger line {line_number} is not an object")
            values.append(value)
        return values

    def states(self) -> dict[str, dict[str, Any]]:
        reservations: dict[str, dict[str, Any]] = {}
        for event in self.events():
            reservation_id = str(event.get("reservation_id", ""))
            kind = str(event.get("event", ""))
            at = str(event.get("at", ""))
            if kind == "reserve" and reservation_id:
                reservations[reservation_id] = {
                    "reserved": float(event.get("cu", 0) or 0),
                    "reserved_at": at,
                    "settled": None,
                    "settled_at": None,
                    "refunded": False,
                    "refunded_at": None,
                }
            elif kind == "settle" and reservation_id:
                state = reservations.setdefault(reservation_id, {
                    "reserved": 0.0,
                    "reserved_at": at,
                    "settled": None,
                    "settled_at": None,
                    "refunded": False,
                    "refunded_at": None,
                })
                state["settled"] = float(event.get("cu_actual", event.get("cu", 0)) or 0)
                state["settled_at"] = at
            elif kind == "refund" and reservation_id and reservation_id in reservations:
                reservations[reservation_id]["refunded"] = True
                reservations[reservation_id]["refunded_at"] = at
        return reservations

    def outstanding_cu(self) -> float:
        return sum(
            state["reserved"]
            for state in self.states().values()
            if state["settled"] is None and not state["refunded"]
        )

    def settled_cu(self) -> float:
        return sum(
            float(state["settled"])
            for state in self.states().values()
            if state["settled"] is not None
        )

    def spent_cu(self) -> float:
        return self.settled_cu() + self.outstanding_cu()

    def spent_today_cu(self, day: str | None = None) -> float:
        target = day or datetime.now(timezone.utc).date().isoformat()
        total = 0.0
        for state in self.states().values():
            if state["settled"] is not None:
                if str(state.get("settled_at", ""))[:10] == target:
                    total += float(state["settled"])
            elif not state["refunded"] and str(state.get("reserved_at", ""))[:10] == target:
                total += float(state["reserved"])
        return round(total, 9)

    def reserve(self, *, reservation_id: str, cu: float, queue_id: str, note: str = "") -> dict[str, Any]:
        return self._append({
            "event": "reserve",
            "reservation_id": reservation_id,
            "queue_id": queue_id,
            "cu": float(cu),
            "note": note,
        })

    def settle(self, *, reservation_id: str, cu_actual: float, queue_id: str, note: str = "") -> dict[str, Any]:
        return self._append({
            "event": "settle",
            "reservation_id": reservation_id,
            "queue_id": queue_id,
            "cu_actual": float(cu_actual),
            "note": note,
        })

    def refund(self, *, reservation_id: str, queue_id: str, note: str = "") -> dict[str, Any]:
        return self._append({
            "event": "refund",
            "reservation_id": reservation_id,
            "queue_id": queue_id,
            "note": note,
        })

    def note(self, *, event: str, queue_id: str = "", cu: float = 0.0, note: str = "") -> dict[str, Any]:
        return self._append({
            "event": event,
            "queue_id": queue_id,
            "cu": float(cu),
            "note": note,
        })

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "events": len(self.events()),
            "settled_cu": round(self.settled_cu(), 9),
            "outstanding_cu": round(self.outstanding_cu(), 9),
            "spent_cu": round(self.spent_cu(), 9),
        }


class ExperimentQueueLedger:
    """Append-only queue with stable queue IDs, revisions and leases."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        value = dict(record)
        value.setdefault("schema", QUEUE_SCHEMA)
        value.setdefault("recorded_at", utcnow())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return value

    def events(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        values: list[dict[str, Any]] = []
        for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise QueueError(f"invalid queue ledger JSON at line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise QueueError(f"queue ledger line {line_number} is not an object")
            values.append(value)
        return values

    def entries(self) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for event in self.events():
            queue_id = str(event.get("queue_id", ""))
            if not queue_id:
                raise QueueError("queue ledger record is missing queue_id")
            revision = int(event.get("revision", 0) or 0)
            previous = latest.get(queue_id)
            if previous is not None and revision <= int(previous.get("revision", 0)):
                raise QueueError(
                    f"queue {queue_id} revision {revision} is not greater than "
                    f"{previous.get('revision')}"
                )
            if revision < 1:
                raise QueueError(f"queue {queue_id} has invalid revision {revision}")
            latest[queue_id] = event
        return latest

    def list(self, statuses: Sequence[str] | None = None) -> list[dict[str, Any]]:
        values = list(self.entries().values())
        if statuses:
            allowed = set(statuses)
            values = [value for value in values if str(value.get("status")) in allowed]
        return sorted(values, key=lambda value: (int(value.get("revision", 0)), value.get("queue_id", "")))

    def history(self, queue_id: str) -> list[dict[str, Any]]:
        return [event for event in self.events() if str(event.get("queue_id")) == queue_id]

    @staticmethod
    def _queue_id(candidate: Mapping[str, Any]) -> str:
        existing = str(candidate.get("queue_id", "")).strip()
        if existing:
            return existing
        identify = {
            "family": str(candidate.get("family", "")),
            "mechanism": str(candidate.get("mechanism", "")),
        }
        return "tei-q-" + _canonical(identify)[:12]

    @staticmethod
    def _digest(candidate: Mapping[str, Any]) -> str:
        payload = dict(candidate)
        payload.pop("queue_id", None)
        return _canonical(payload)

    @staticmethod
    def find_already_tested(
        candidate: Mapping[str, Any],
        already_tested: Sequence[Mapping[str, Any]],
        *,
        threshold: float = 0.55,
    ) -> Mapping[str, Any] | None:
        claim = candidate.get("claim") if isinstance(candidate.get("claim"), Mapping) else {}
        family = str(candidate.get("family", ""))
        text = " ".join([
            family,
            str(candidate.get("mechanism", "")),
            str(claim.get("text", "")),
        ])
        family_key = _tokens(family)
        for tested in already_tested:
            tested_family = str(tested.get("family", ""))
            if family_key and family_key == _tokens(tested_family):
                return tested
            tested_text = f"{tested_family} {tested.get('result', '')}"
            tested_tokens = _tokens(tested_text)
            coverage = (
                len(_tokens(text) & tested_tokens) / len(tested_tokens)
                if tested_tokens else 0.0
            )
            if max(_similarity(text, tested_text), coverage) >= threshold:
                return tested
        return None

    def _gate(
        self,
        candidate: Mapping[str, Any],
        *,
        policy: BudgetPolicy,
        known_evidence_ids: set[str],
        material_floor: float,
        qualifying_families: set[str],
        dry_run: bool,
    ) -> list[str]:
        reasons: list[str] = []
        family = str(candidate.get("family", "")).strip()
        mechanism = str(candidate.get("mechanism", "")).strip()
        claim = candidate.get("claim")
        if not family:
            reasons.append("family is required")
        if not mechanism:
            reasons.append("mechanism is required")
        if not isinstance(claim, Mapping):
            reasons.append("claim object is required")
            claim = {}
        if not str(claim.get("text", "")).strip():
            reasons.append("claim.text is required")
        if not str(claim.get("testable_prediction", "")).strip():
            reasons.append("claim.testable_prediction is required")
        if not str(claim.get("metric", "")).strip():
            reasons.append("claim.metric is required")
        compatibility = str(candidate.get("compatibility", "")).strip()
        if compatibility not in {
            "exact_index_compatible", "reembed_same_model", "reembed_new_model",
        }:
            reasons.append(f"invalid compatibility: {compatibility or 'missing'}")
        speedup = candidate.get("expected_speedup")
        conservative = 0.0
        if isinstance(speedup, Mapping):
            try:
                conservative = float(speedup.get("conservative", 0) or 0)
            except (TypeError, ValueError):
                reasons.append("expected_speedup.conservative must be numeric")
        else:
            reasons.append("expected_speedup object is required")
        if conservative < material_floor and family not in qualifying_families:
            reasons.append(
                f"conservative floor {conservative:g}x is below the material gate {material_floor:g}x"
            )
        first_test = candidate.get("first_test")
        if not isinstance(first_test, Mapping):
            reasons.append("first_test object is required")
        else:
            try:
                budget = float(first_test.get("budget_cu", -1))
            except (TypeError, ValueError):
                budget = -1
            if budget < 0:
                reasons.append("first_test.budget_cu is required")
            elif not dry_run and budget <= 0:
                reasons.append("first_test.budget_cu must be positive for a real claim")
            elif budget > policy.per_experiment_limit_cu:
                reasons.append(
                    f"first_test.budget_cu {budget:g} exceeds the per-experiment cap "
                    f"{policy.per_experiment_limit_cu:g}"
                )
            if not str(first_test.get("scope", "")).strip():
                reasons.append("first_test.scope is required")
        if not str(candidate.get("stop_condition", "")).strip():
            reasons.append("stop_condition is required")
        if not str(candidate.get("quality_risk", "")).strip():
            reasons.append("quality_risk is required")
        evidence = candidate.get("evidence") or []
        if evidence and not isinstance(evidence, list):
            reasons.append("evidence must be a list")
            evidence = []
        if evidence:
            cited = {
                str(item.get("paper_id", "")).removeprefix("arxiv:")
                for item in evidence if isinstance(item, Mapping) and item.get("paper_id")
            }
            if known_evidence_ids:
                missing = sorted(cited - known_evidence_ids)
                if missing:
                    reasons.append("citations absent from retrieved evidence: " + ", ".join(missing))
        else:
            strength = str(candidate.get("evidence_strength", ""))
            if not str(candidate.get("engineering_inference", "")).strip():
                reasons.append("evidence is empty and no engineering_inference is declared")
            elif strength not in {"engineering_derivation", "analogy_only"}:
                reasons.append(
                    "evidence is empty; evidence_strength must declare engineering_derivation or analogy_only"
                )
        critique = candidate.get("critique")
        if isinstance(critique, Mapping):
            verdict = str(critique.get("verdict", ""))
            if verdict == "discard":
                reasons.append("adversarial critique verdict is discard")
            elif verdict == "revise":
                reasons.append("adversarial critique requires revision before queue admission")
        return reasons

    def propose(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        source_cycle: str,
        already_tested: Sequence[Mapping[str, Any]] = (),
        policy: BudgetPolicy | None = None,
        known_evidence_ids: Iterable[str] = (),
        material_floor: float = 1.7,
        qualifying_families: Iterable[str] = (),
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        active_policy = policy or BudgetPolicy()
        known = {str(value).removeprefix("arxiv:") for value in known_evidence_ids}
        qualifying = {str(value) for value in qualifying_families}
        latest = self.entries()
        results: list[dict[str, Any]] = []
        for raw in candidates:
            candidate = dict(raw)
            queue_id = self._queue_id(candidate)
            digest = self._digest(candidate)
            previous = latest.get(queue_id)
            if previous is not None and previous.get("digest") == digest:
                skipped = dict(previous)
                skipped["skipped"] = "duplicate"
                results.append(skipped)
                continue
            gate_reasons = self._gate(
                candidate,
                policy=active_policy,
                known_evidence_ids=known,
                material_floor=material_floor,
                qualifying_families=qualifying,
                dry_run=dry_run,
            )
            repeat = self.find_already_tested(candidate, already_tested)
            changed_premise = str(candidate.get("changed_premise", "") or "").strip()
            if repeat is not None and not changed_premise:
                gate_reasons.append(
                    "anti-repeat: family overlaps already-tested result "
                    f"'{repeat.get('family', 'unknown')}'; provide changed_premise to revisit"
                )
            status = "approved" if not gate_reasons else ("rejected" if repeat is not None and not changed_premise else "proposed")
            revision = int(previous.get("revision", 0)) + 1 if previous else 1
            record = {
                "queue_id": queue_id,
                "revision": revision,
                "event": "proposed",
                "status": status,
                "family": str(candidate.get("family", "")),
                "mechanism": str(candidate.get("mechanism", "")),
                "claim": dict(candidate.get("claim") or {}),
                "hypothesis": candidate,
                "digest": digest,
                "source_cycle": source_cycle,
                "gate": {
                    "decision": status,
                    "reasons": gate_reasons,
                    "policy": active_policy.to_dict(),
                    "material_floor": material_floor,
                    "dry_run": bool(dry_run),
                },
                "lease": None,
                "receipt": None,
                "reason": None,
            }
            self._append(record)
            latest[queue_id] = record
            results.append(record)
        return results

    def _transition(
        self,
        queue_id: str,
        *,
        status: str,
        event: str,
        reason: str | None = None,
        receipt: Mapping[str, Any] | None | object = _UNSET,
        lease: Mapping[str, Any] | None | object = _UNSET,
        allowed_from: Sequence[str],
        cu_spent: float | None = None,
    ) -> dict[str, Any]:
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        if str(latest.get("status")) not in set(allowed_from):
            raise QueueError(
                f"queue {queue_id} is {latest.get('status')}, expected one of {list(allowed_from)}"
            )
        record = {
            **latest,
            "revision": int(latest.get("revision", 0)) + 1,
            "event": event,
            "status": status,
            "recorded_at": utcnow(),
            "lease": latest.get("lease") if lease is _UNSET else (dict(lease) if lease is not None else None),
            "receipt": latest.get("receipt") if receipt is _UNSET else (dict(receipt) if receipt is not None else None),
            "reason": reason if reason is not None else latest.get("reason"),
        }
        if cu_spent is not None:
            record["cu_spent"] = float(cu_spent)
        self._append(record)
        return record

    def claim(
        self,
        queue_id: str,
        *,
        runner: str,
        budget_cu: float,
        policy: BudgetPolicy,
        manual_trigger: bool,
        cu_ledger: CuLedger | None = None,
        ttl_minutes: int = 180,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        reasons = policy.check_claim(
            budget_cu,
            cu_ledger,
            manual_trigger=manual_trigger,
            dry_run=dry_run,
        )
        if reasons:
            raise QueueError(f"queue {queue_id} claim blocked", reasons)
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        current_status = str(latest.get("status"))
        expired_reservation = None
        if current_status == "claimed":
            lease = latest.get("lease") or {}
            expires = str(lease.get("expires_at", ""))
            if expires and datetime.fromisoformat(expires) > datetime.now(timezone.utc):
                raise QueueError(f"queue {queue_id} is already claimed by {lease.get('runner', 'unknown')}")
            expired_reservation = f"{queue_id}:r{int(latest.get('revision', 0))}"
        elif current_status != "approved":
            raise QueueError(f"queue {queue_id} is {current_status}, only approved items can be claimed")
        claimed_at = datetime.now(timezone.utc)
        lease = {
            "runner": runner,
            "claimed_at": claimed_at.isoformat(),
            "expires_at": (claimed_at + timedelta(minutes=ttl_minutes)).isoformat(),
            "budget_cu": float(budget_cu),
            "dry_run": bool(dry_run),
        }
        record = self._transition(
            queue_id,
            status="claimed",
            event="claimed",
            lease=lease,
            allowed_from=("approved", "claimed"),
        )
        if cu_ledger is not None:
            if expired_reservation is not None:
                cu_ledger.refund(
                    reservation_id=expired_reservation,
                    queue_id=queue_id,
                    note="expired lease reclaimed",
                )
            cu_ledger.reserve(
                reservation_id=f"{queue_id}:r{record['revision']}",
                cu=0.0 if dry_run else budget_cu,
                queue_id=queue_id,
                note="dry-run zero-CU claim" if dry_run else "manual claim",
            )
        return record

    def release(
        self,
        queue_id: str,
        *,
        runner: str,
        reason: str = "",
        cu_ledger: CuLedger | None = None,
    ) -> dict[str, Any]:
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        lease = latest.get("lease") or {}
        if lease.get("runner") and lease.get("runner") != runner:
            raise QueueError(f"queue {queue_id} is leased to {lease.get('runner')}")
        record = self._transition(
            queue_id,
            status="approved",
            event="released",
            reason=reason,
            lease=None,
            allowed_from=("claimed",),
        )
        if cu_ledger is not None:
            cu_ledger.refund(
                reservation_id=f"{queue_id}:r{int(latest.get('revision', 0))}",
                queue_id=queue_id,
                note="released before execution",
            )
        return record

    def complete(
        self,
        queue_id: str,
        *,
        receipt: Mapping[str, Any],
        cu_spent: float,
        cu_ledger: CuLedger | None = None,
    ) -> dict[str, Any]:
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        record = self._transition(
            queue_id,
            status="completed",
            event="completed",
            receipt=receipt,
            lease=None,
            allowed_from=("claimed",),
            cu_spent=cu_spent,
        )
        if cu_ledger is not None:
            cu_ledger.settle(
                reservation_id=f"{queue_id}:r{int(latest.get('revision', 0))}",
                cu_actual=cu_spent,
                queue_id=queue_id,
                note=f"completed revision {record['revision']}",
            )
        return record

    def fail(
        self,
        queue_id: str,
        *,
        reason: str,
        receipt: Mapping[str, Any] | None = None,
        cu_ledger: CuLedger | None = None,
        cu_spent: float = 0.0,
    ) -> dict[str, Any]:
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        record = self._transition(
            queue_id,
            status="failed",
            event="failed",
            reason=reason,
            receipt=receipt,
            lease=None,
            allowed_from=("claimed",),
            cu_spent=cu_spent,
        )
        if cu_ledger is not None:
            cu_ledger.settle(
                reservation_id=f"{queue_id}:r{int(latest.get('revision', 0))}",
                cu_actual=cu_spent,
                queue_id=queue_id,
                note="failed execution",
            )
        return record

    def reject(
        self,
        queue_id: str,
        *,
        reason: str,
        cu_ledger: CuLedger | None = None,
    ) -> dict[str, Any]:
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        record = self._transition(
            queue_id,
            status="rejected",
            event="rejected",
            reason=reason,
            lease=None,
            allowed_from=ACTIVE_STATUSES,
        )
        if cu_ledger is not None and latest.get("status") == "claimed":
            cu_ledger.refund(
                reservation_id=f"{queue_id}:r{int(latest.get('revision', 0))}",
                queue_id=queue_id,
                note="rejected while claimed",
            )
        return record

    def defer(
        self,
        queue_id: str,
        *,
        reason: str,
        cu_ledger: CuLedger | None = None,
    ) -> dict[str, Any]:
        latest = self.entries().get(queue_id)
        if latest is None:
            raise QueueError(f"unknown queue_id: {queue_id}")
        record = self._transition(
            queue_id,
            status="deferred",
            event="deferred",
            reason=reason,
            lease=None,
            allowed_from=ACTIVE_STATUSES,
        )
        if cu_ledger is not None and latest.get("status") == "claimed":
            cu_ledger.refund(
                reservation_id=f"{queue_id}:r{int(latest.get('revision', 0))}",
                queue_id=queue_id,
                note="deferred while claimed",
            )
        return record

    def import_entries(self, entries: Sequence[Mapping[str, Any]]) -> int:
        """Bootstrap the ledger from a previous ``latest.json`` queue snapshot."""

        latest = self.entries()
        imported = 0
        for raw in entries:
            if isinstance(raw, str):
                raw = {"family": raw}
            if not isinstance(raw, Mapping):
                continue
            candidate = dict(raw.get("hypothesis") or raw)
            candidate.setdefault("family", raw.get("family", ""))
            candidate.setdefault("mechanism", raw.get("mechanism", ""))
            candidate.setdefault("claim", raw.get("claim", {}))
            queue_id = str(raw.get("queue_id") or self._queue_id(candidate))
            if queue_id in latest:
                continue
            digest = str(raw.get("digest") or self._digest(candidate))
            record = {
                "schema": QUEUE_SCHEMA,
                "queue_id": queue_id,
                "revision": int(raw.get("revision", 1) or 1),
                "event": "imported",
                "status": str(raw.get("status", "proposed")),
                "family": str(candidate.get("family", "")),
                "mechanism": str(candidate.get("mechanism", "")),
                "claim": dict(candidate.get("claim") or {}),
                "hypothesis": candidate,
                "digest": digest,
                "source_cycle": str(raw.get("source_cycle", "resume:latest.json")),
                "gate": raw.get("gate") or {"decision": "imported", "reasons": []},
                "lease": raw.get("lease"),
                "receipt": raw.get("receipt"),
                "reason": raw.get("reason"),
                "recorded_at": utcnow(),
            }
            self._append(record)
            latest[queue_id] = record
            imported += 1
        return imported

    def summary(self) -> dict[str, Any]:
        entries = list(self.entries().values())
        counts: dict[str, int] = {}
        for entry in entries:
            status = str(entry.get("status"))
            counts[status] = counts.get(status, 0) + 1
        return {
            "path": str(self.path),
            "entries": len(entries),
            "counts": counts,
            "active": sum(1 for entry in entries if entry.get("status") in ACTIVE_STATUSES),
            "terminal": sum(1 for entry in entries if entry.get("status") in TERMINAL_STATUSES),
        }
