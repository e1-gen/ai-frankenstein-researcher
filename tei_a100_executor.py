"""Local colab-A100 job contract preparation with mandatory teardown.

This module never launches a GPU session or contacts a remote host. It writes
the contract artifacts consumed by a human-authorized executor: ``manifest.json``,
``gate.log`` and ``summary.json``.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

CONTRACT_SCHEMA = "frankenstein-colab-a100-contract-v1"


@dataclass(frozen=True)
class A100Job:
    queue_id: str
    revision: int
    family: str
    mechanism: str
    claim: Mapping[str, Any] = field(default_factory=dict)
    command: str = ""
    inputs: Sequence[str] = field(default_factory=tuple)
    budget_cu: float = 0.0
    stop_condition: str = ""
    quality_gate: str = ""
    dry_run: bool = False


def _teardown_block() -> dict[str, Any]:
    return {
        "required": True,
        "steps": [
            "stop any active colab session and release the GPU",
            "persist receipts and settled CU usage before completion",
            "record teardown confirmation in summary.json",
        ],
    }


def prepare_job(job: A100Job, out_dir: str | Path, dry_run: bool = False) -> dict[str, Any]:
    """Write an awaiting-authorization job contract and return its manifest."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    effective_dry_run = bool(dry_run or job.dry_run)
    launch_status = "dry_run" if effective_dry_run else "awaiting_manual_authorization"
    created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest: dict[str, Any] = {
        "schema": CONTRACT_SCHEMA,
        "created_utc": created_utc,
        "queue_id": job.queue_id,
        "revision": int(job.revision),
        "family": job.family,
        "mechanism": job.mechanism,
        "claim": dict(job.claim),
        "command": job.command,
        "inputs": list(job.inputs),
        "budget_cu": float(job.budget_cu),
        "stop_condition": job.stop_condition,
        "quality_gate": job.quality_gate,
        "dry_run": effective_dry_run,
        "launch_status": launch_status,
        "gpu_launched": False,
        "teardown": _teardown_block(),
        "artifacts": {"gate_log": "gate.log", "summary": "summary.json"},
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    gate_lines = [
        f"{created_utc} prepared contract for {job.queue_id} revision {job.revision}",
        f"launch_status={launch_status}",
        "gpu_launched=false",
        "explicit human authorization required before execution",
    ]
    (target / "gate.log").write_text("\n".join(gate_lines) + "\n", encoding="utf-8")
    summary = {
        "schema": CONTRACT_SCHEMA,
        "created_utc": created_utc,
        "queue_id": job.queue_id,
        "revision": int(job.revision),
        "status": launch_status,
        "gpu_launched": False,
        "budget_cu": float(job.budget_cu),
        "teardown_required": True,
        "job": asdict(job),
    }
    (target / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
