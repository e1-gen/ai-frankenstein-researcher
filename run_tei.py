#!/usr/bin/env python3
"""Evidence-grounded TEI speedup research using Frankenstein + unified MyBase."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from memory.tei_store import TeiAgentMemory
from profiles import tei
from research_only import _llm_post, get_token_summary
from retrieval import MultiHopSearcher, create_backend


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TEI_FORK = Path(os.environ.get("TEI_FORK_PATH", "./tei_fork"))
DEFAULT_MYBASE_ROOT = Path(os.environ.get("MYBASE_ROOT", "./mybase"))
DEFAULT_OUTPUT = REPO_ROOT / "research_memory" / "tei" / "latest.json"
DEFAULT_MEMORY_DIR = REPO_ROOT / "research_memory" / "tei"
TEI_HISTORY_FILES = (
    "docs/TEI_NATIVE_V5_RESULTS.md",
    "docs/TEI_COMPUTE_V6_RESULTS.md",
    "docs/TEI_CANDLE_FP8_AUDIT.md",
    "docs/H100_FAST_TEI_GOAL.md",
    "docs/ARTIFACT_STORAGE_MAP.md",
)
MYBASE_HISTORY_FILES = (
    "docs/H100_TEI_FORK_BENCHMARKS.md",
    "docs/H100_FP8_BENCHMARK_REPORT.md",
    "docs/EMBEDDING_ENGINE_LANDSCAPE.md",
    "docs/FAST_EMBEDDER_PLAN.md",
    "GOAL_BGE_TEI_MAX_SPEED.md",
    "GOAL_H100_TEI_FORK.md",
)
RECEIPT_GLOBS = (
    "benchmarks/tei-native-v5/*.json",
    "benchmarks/tei-compute-v6/*.json",
    "benchmarks/tei-compute-v6/**/summary.json",
    "benchmarks/tei-compute-v6/**/quality.json",
    "benchmarks/tei-compute-v6/**/retrieval-quality.json",
    "benchmarks/tei-fork/*.json",
    "benchmarks/tei-fork/*.jsonl",
    "benchmarks/pipeline/*.json",
    "benchmarks/pipeline/*.jsonl",
    "benchmarks/ablation/*.json",
    "benchmarks/ablation/*.jsonl",
    "benchmarks/tei-*.jsonl",
    "benchmarks/*worker*.json",
)
MAX_HISTORY_DOCUMENT_CHARS = 6_000
MAX_HISTORY_PROMPT_CHARS = 72_000


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_history(
    root: Path,
    mybase_root: Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Load curated prior TEI research, not just the newest fork reports."""
    sections: list[str] = []
    provenance: list[dict[str, Any]] = []
    sources = [("tei_fork", root, TEI_HISTORY_FILES)]
    if mybase_root is not None:
        sources.append(("mybase", mybase_root, MYBASE_HISTORY_FILES))
    for source, source_root, relative_paths in sources:
        for relative in relative_paths:
            path = source_root / relative
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            excerpt = text[:MAX_HISTORY_DOCUMENT_CHARS]
            sections.append(f"## [{source}] {relative}\n{excerpt}")
            provenance.append({
                "source": source,
                "path": str(path),
                "bytes": path.stat().st_size,
                "chars_loaded": len(excerpt),
                "sha256": _file_digest(path),
            })
    if not sections:
        raise FileNotFoundError(f"no TEI history reports found under {root}")
    return "\n\n".join(sections), provenance


def _inventory_prior_receipts(root: Path, mybase_root: Path) -> list[dict[str, Any]]:
    """Inventory machine-readable receipts without injecting bulky rowmaps into prompts."""
    by_path: dict[str, dict[str, Any]] = {}
    for source, source_root in (("tei_fork", root), ("mybase", mybase_root)):
        if not source_root.is_dir():
            continue
        for pattern in RECEIPT_GLOBS:
            for path in source_root.glob(pattern):
                if not path.is_file() or path.stat().st_size > 64 * 1024:
                    continue
                key = str(path.resolve())
                by_path[key] = {
                    "source": source,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": _file_digest(path),
                }
    return [by_path[key] for key in sorted(by_path)]


def _collect_evidence(backend: Any, questions: list[str], max_hops: int, top_k: int) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    by_id: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    for question in questions:
        artifact = None
        for attempt in range(1, 4):
            try:
                artifact = MultiHopSearcher(
                    backend=backend,
                    max_hops=max_hops,
                    top_k_per_query=top_k,
                    max_queries_per_hop=3,
                ).search(question)
                break
            except Exception as exc:  # noqa: BLE001 - preserve partial research on transient backend errors
                if attempt == 3:
                    errors.append({"question": question, "error": f"{type(exc).__name__}: {exc}"})
                else:
                    time.sleep(attempt)
        if artifact is None:
            continue
        for item in artifact.evidences:
            evidence_id = str(item.get("arxiv_id") or item.get("title"))
            candidate = dict(item)
            candidate["research_axis"] = question
            if evidence_id not in by_id or float(candidate.get("score", 0)) > float(by_id[evidence_id].get("score", 0)):
                by_id[evidence_id] = candidate
    return (
        sorted(by_id.values(), key=lambda item: (-float(item.get("score", 0)), item.get("title", ""))),
        errors,
    )


def _load_cached_evidence(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for item in payload.get("evidence", []):
        value = dict(item)
        value["arxiv_id"] = value.get("arxiv_id") or value.get("id")
        result.append(value)
    return result


def _load_previous_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"previous TEI state must be a JSON object: {path}")
    return payload


def _load_experiment_feedback(paths: list[Path]) -> list[dict[str, Any]]:
    """Load completed experiment receipts for the next reasoning/retrieval cycle."""
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"experiment result not found: {path}")
        if path.suffix == ".jsonl":
            values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            value = json.loads(path.read_text(encoding="utf-8"))
            values = value if isinstance(value, list) else [value]
        for value in values:
            if not isinstance(value, dict):
                raise ValueError(f"experiment result must contain JSON objects: {path}")
            record = dict(value)
            record.setdefault("source_path", str(path))
            records.append(record)
    return records


def _merge_evidence(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for group in groups:
        for item in group:
            evidence_id = str(item.get("arxiv_id") or item.get("id") or item.get("title"))
            if evidence_id not in by_id or float(item.get("score", 0) or 0) > float(by_id[evidence_id].get("score", 0) or 0):
                by_id[evidence_id] = dict(item)
    return sorted(by_id.values(), key=lambda item: (-float(item.get("score", 0) or 0), item.get("title", "")))


def _compact_evidence(evidence: list[dict[str, Any]], limit: int | None = 160) -> list[dict[str, Any]]:
    compact = []
    selected = evidence if limit is None else evidence[:limit]
    for item in selected:
        compact.append({
            "id": item.get("arxiv_id"),
            "title": item.get("title"),
            "score": item.get("score"),
            "published": item.get("published"),
            "url": item.get("url"),
            "abstract": (item.get("abstract") or "")[:1200],
            "research_axis": item.get("research_axis"),
        })
    return compact


def _parse_discovery(raw: str) -> dict[str, Any]:
    value = raw.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise ValueError("discovery output must be a JSON object")
    if not isinstance(payload.get("questions"), list):
        raise ValueError("discovery output must contain a questions list")
    return payload


def _discover(
    history: str,
    previous_synthesis: dict[str, Any] | None = None,
    experiment_feedback: list[dict[str, Any]] | None = None,
    memory_orientation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt = f"""Map the unconstrained research space for accelerating this measured embedding pipeline.

BASELINE
{json.dumps(tei.BASELINE, ensure_ascii=False, indent=2)}

ALREADY TESTED
{json.dumps(tei.ALREADY_TESTED, ensure_ascii=False, indent=2)}

MEASURED HISTORY
{history[:MAX_HISTORY_PROMPT_CHARS]}

PREVIOUS RESEARCH STATE
{json.dumps(previous_synthesis or {}, ensure_ascii=False)[:24000]}

NEW EXPERIMENT FEEDBACK
{json.dumps(experiment_feedback or [], ensure_ascii=False)[:16000]}

PERSISTENT FRANKENSTEIN MEMORY ORIENTATION
{json.dumps(memory_orientation or {}, ensure_ascii=False)[:48000]}

    The >= 2.0x goal is only the research orientation, not a boundary on what
may be researched. Any measured improvement counts; acceptance and stop
thresholds are set by the project owner. Search for the maximum credible end-to-end and effective-corpus throughput. Explicitly
investigate order-of-magnitude aspirations {tei.ASPIRATIONAL_SPEEDUPS}, but never report them as achieved
without receipts. Keep raw encoder speed, work avoided by reuse/deduplication, and index-build/storage gains
as separate metrics.
Return:
{{
  "questions": [{{"family": "...", "question": "standalone MyBase search query", "why": "..."}}],
  "cross_domain_analogies": [{{"source_field": "...", "transfer_hypothesis": "...", "search_query": "..."}}],
  "combinations_to_investigate": [{{"families": ["..."], "reason": "..."}}],
  "next_cycle_seeds": ["questions that require evidence not expected in the first retrieval"]
}}

Questions must be distinct and evidence-searchable. Ask follow-up questions that resolve contradictions,
explain experiment results, or fill gaps in the previous state. Do not repeat already answered questions
unless new experiment evidence changed the premise. Cover conventional and unconventional paths; do not
cap the list merely to make a neat shortlist. JSON only."""
    return _parse_discovery(_llm_post(
        [
            {"role": "system", "content": tei.DISCOVERY_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=5000,
        temperature=0.2,
        timeout=180,
        retries=2,
    ))


def _questions_from_discovery(
    discovery: dict[str, Any] | None,
    *,
    additional: list[str] | None = None,
    include_seeds: bool = True,
    seen: set[str] | None = None,
) -> list[str]:
    questions = list(tei.RESEARCH_SEEDS) if include_seeds else []
    if discovery:
        questions.extend(
            str(item.get("question", "")).strip()
            for item in discovery.get("questions", []) if isinstance(item, dict)
        )
        questions.extend(
            str(item.get("search_query", "")).strip()
            for item in discovery.get("cross_domain_analogies", []) if isinstance(item, dict)
        )
        questions.extend(
            str(item).strip() for item in discovery.get("next_cycle_seeds", [])
        )
    questions.extend(additional or [])
    # Deduplication is not narrowing: it avoids paying twice for identical retrieval.
    unique = list(dict.fromkeys(question for question in questions if question))
    return [question for question in unique if question not in (seen or set())]


def _build_prompt(
    history: str,
    evidence: list[dict[str, Any]],
    previous_synthesis: dict[str, Any] | None = None,
    experiment_feedback: list[dict[str, Any]] | None = None,
    memory_orientation: dict[str, Any] | None = None,
) -> str:
    evidence_text = json.dumps(_compact_evidence(evidence), ensure_ascii=False)
    return f"""TARGET
Maximize end-to-end and effective-corpus embedding throughput over the accepted 100k BGE-M3 native-writer
baseline. >= 2.0x is the research orientation, not the research ceiling (any measured improvement counts;
acceptance and stop thresholds are set by the project owner).
Explicitly explore credible order-of-magnitude paths around {tei.ASPIRATIONAL_SPEEDUPS}, without treating
those aspirations as claims. There is no arbitrary limit on candidate count. Group duplicates into
mechanism families.

MEASURED BASELINE
{json.dumps(tei.BASELINE, ensure_ascii=False, indent=2)}

ALREADY TESTED OR ACCEPTED
{json.dumps(tei.ALREADY_TESTED, ensure_ascii=False, indent=2)}

LOCAL MEASURED REPORTS
{history[:MAX_HISTORY_PROMPT_CHARS]}

MYBASE EVIDENCE
{evidence_text}

PREVIOUS RESEARCH STATE
{json.dumps(previous_synthesis or {}, ensure_ascii=False)[:24000]}

COMPLETED EXPERIMENT FEEDBACK
{json.dumps(experiment_feedback or [], ensure_ascii=False)[:16000]}

PERSISTENT FRANKENSTEIN MEMORY ORIENTATION
{json.dumps(memory_orientation or {}, ensure_ascii=False)[:48000]}

REASONING RULES
- Use Amdahl reasoning. The measured pipeline is about 80% GPU kernels, so a host-only tweak cannot reach 2x.
- Distinguish reducing FLOPs/tokens/layers from merely using faster kernels.
- Do not claim that reducing output dimensions reduces encoder compute unless the architecture itself changes.
- Explicitly evaluate fixed-depth student distillation; do not substitute classifier early-exit evidence for
  sentence-embedding evidence without stating the transfer risk.
- Treat long-context token-pruning results cautiously because our maximum sequence is 2048, not 128K.
- Do not repeat FA3, scheduler, TensorRT FP8, or selective FP8 experiments unless the proposed mechanism is materially new.
- Re-embedding is allowed, but declare it and include migration cost and multilingual/legal quality gates.
- Research candidates are not filtered by the 2x target. Estimate their impact honestly; the separate
  deterministic gate decides which ones enter the paid experiment queue.
- Preserve sensible immature/smaller ideas in later_candidates with a revisit trigger. Do not call them rejected.
- Rank by expected information gained per dollar before expected speedup.
- Report raw encoder throughput, effective throughput from skipped/reused work, and Turbo4/index-build
  gains separately. Never count storage compression as GPU embedding acceleration.
- The default serving target is dense retrieval in native Qdrant Turbo4 plus existing filters and graph/PPR.
  Add lexical or ColBERT only when a measured legal-query failure justifies them.
- MyBase currently provides broad title/abstract retrieval. For a candidate that can change ranking,
  implementation or paid execution, identify which primary full papers and exact methods/tables/ablations
  must be read before authorization; never present an abstract-only inference as full-text verification.
- Treat each hypothesis as a living record. New evidence, code inspection and experiment receipts must
  confirm, revise, defer or reject it and must generate follow-up searches for every material unknown or
  contradiction.
- No proposed first experiment may be a full overnight/corpus run or exceed ten charged H100 minutes.
- Treat experiment output as new evidence: explain surprises and issue new MyBase questions when facts are missing.
- Do not repeat a prior benchmark unless a new mechanism or a confound makes the old result non-dispositive.

Return exactly this JSON object:
{{
  "thesis": "what the measured bottleneck implies",
  "research_candidates": [{{
    "family": "distinct mechanism family",
    "compatibility": "exact_index_compatible|reembed_same_model|reembed_new_model",
    "mechanism": "what work disappears or becomes faster",
    "evidence": [{{"paper_id": "...", "supported_claim": "only what evidence supports"}}],
    "engineering_inference": "explicit inference beyond papers",
    "evidence_strength": "strong|medium|weak|analogy_only",
    "speedup_range": {{"conservative": 0.0, "expected": 0.0, "upper": 0.0}},
    "quality_risk": "specific retrieval risk",
    "migration_cost": "in-place rebuild implications",
    "first_test": {{"scope": "smallest discriminating test", "metric": "...", "budget_minutes": 0}},
    "stop_condition": "kill condition before expensive benchmark",
    "next_if_passes": "next staged test"
  }}],
  "portfolios": [{{
    "families": ["orthogonal family names"],
    "combined_speedup_floor": 0.0,
    "why_multiplicative": "or why gains are not multiplicative",
    "test_order": ["cheapest first"]
  }}],
  "later_candidates": [{{
    "family": "...", "reason_not_now": "...", "revisit_trigger": "..."
  }}],
  "already_tested": {json.dumps(tei.ALREADY_TESTED, ensure_ascii=False)},
  "recommended_research_action": "one cheapest evidence/code-analysis action, no GPU launch",
  "open_research_questions": ["facts or new directions for the next research cycle"]
}}"""


def _critic_prompt(synthesis: dict[str, Any], evidence: list[dict[str, Any]]) -> str:
    cited_ids = {
        str(cite.get("paper_id", "")).removeprefix("arxiv:")
        for candidate in synthesis.get("research_candidates", [])
        for cite in candidate.get("evidence", [])
    }
    evidence_by_id = {
        str(item.get("arxiv_id", "")).removeprefix("arxiv:"): item
        for item in evidence
    }
    cited_evidence = _compact_evidence(
        [evidence_by_id[value] for value in cited_ids if value in evidence_by_id], limit=40,
    )
    return f"""Audit and revise this plan before any GPU work.

PLAN
{json.dumps(synthesis, ensure_ascii=False, indent=2)}

CITED MYBASE EVIDENCE
{json.dumps(cited_evidence, ensure_ascii=False, indent=2)}

MANDATORY CHECKS
- Candidate count is evidence-driven; do not impose a numeric limit or delete distinct research paths.
- Speed thresholds apply only later to the paid experiment queue, not to research_candidates.
- Multiplying two gains that attack the same FLOPs is forbidden.
- Classification early-exit evidence does not directly prove embedding quality.
- 128K token-pruning evidence does not directly establish gains at 2048 tokens.
- Sparsity that changes activations or weights is not exact-index-compatible.
- Every cited paper must exist in CITED MYBASE EVIDENCE and support only the attributed claim.
- First charged GPU test <= 10 minutes; implementation/build time must be stated separately.
- Preserve immature ideas in later_candidates with a concrete revisit trigger.

Return the same exact top-level JSON schema, corrected. JSON only."""


def _parse_json(raw: str) -> dict[str, Any]:
    value = raw.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("synthesis output must be a JSON object")
    required = {"thesis", "research_candidates", "portfolios", "later_candidates", "already_tested", "recommended_research_action", "open_research_questions"}
    missing = sorted(required - set(parsed))
    if missing:
        raise ValueError(f"synthesis missing fields: {', '.join(missing)}")
    return parsed


def _build_experiment_queue(synthesis: dict[str, Any], evidence: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Derive a paid queue without deleting or mutating the research map.

    Any measured improvement counts, so the conservative floor is recorded as
    an advisory note, never a rejection reason. The queue still requires cited
    evidence, a <=10-minute first gate and a changed premise for already-tested
    families; execution itself needs an explicit human-approved CU limit.
    """
    known_ids = {str(item.get("arxiv_id", "")).removeprefix("arxiv:") for item in evidence}
    qualifying_portfolio_families = {
        family
        for portfolio in synthesis.get("portfolios", [])
        if float(portfolio.get("combined_speedup_floor", 0) or 0) >= tei.TARGET_SPEEDUP
        for family in portfolio.get("families", [])
    }
    queue: list[dict[str, Any]] = []
    decisions: list[dict[str, str]] = []
    for candidate in synthesis.get("research_candidates", []):
        family = str(candidate.get("family", "unnamed"))
        floor = float((candidate.get("speedup_range") or {}).get("conservative", 0) or 0)
        budget = float((candidate.get("first_test") or {}).get("budget_minutes", 999) or 999)
        cited = {
            str(item.get("paper_id", "")).removeprefix("arxiv:")
            for item in candidate.get("evidence", []) if item.get("paper_id")
        }
        reasons = []
        advisory = []
        if floor < tei.MATERIAL_FLOOR and family not in qualifying_portfolio_families:
            # Advisory only: recorded, never a rejection.
            advisory.append(f"conservative floor {floor:.2f}x below {tei.MATERIAL_FLOOR:.2f}x; counted under the project policy")
        if budget > 10:
            reasons.append(f"first GPU gate is {budget:g} minutes, above the 10-minute cap")
        missing = sorted(cited - known_ids)
        if missing:
            reasons.append("citations absent from retrieved evidence: " + ", ".join(missing))
        if reasons:
            reason = "; ".join(reasons)
            decisions.append({"family": family, "decision": "research_only", "reason": reason})
        else:
            queue.append(candidate)
            note = "passed deterministic gates" + (
                f" ({'; '.join(advisory)})" if advisory else "")
            decisions.append({"family": family, "decision": "paid_queue", "reason": note})
    return queue, decisions


def _followup_questions(discovery: dict[str, Any] | None, synthesis: dict[str, Any]) -> list[str]:
    questions = [str(value).strip() for value in synthesis.get("open_research_questions", [])]
    if discovery:
        questions.extend(str(value).strip() for value in discovery.get("next_cycle_seeds", []))
    return list(dict.fromkeys(value for value in questions if value))


def _questions_in_state(state: dict[str, Any]) -> list[str]:
    questions = [str(value) for value in state.get("research_questions", []) if value]
    for cycle in state.get("cycles", []):
        questions.extend(str(value) for value in cycle.get("research_questions", []) if value)
    return list(dict.fromkeys(questions))


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frankenstein open-ended TEI speed research profile")
    parser.add_argument("--mybase-url", default=os.environ.get("MYBASE_SEARCH_URL", "http://127.0.0.1:26337/search"))
    parser.add_argument("--tei-fork", type=Path, default=DEFAULT_TEI_FORK)
    parser.add_argument("--mybase-root", type=Path, default=DEFAULT_MYBASE_ROOT)
    parser.add_argument("--memory-dir", type=Path, default=DEFAULT_MEMORY_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-hops", type=int, choices=(1, 2), default=1)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--synthesize", action="store_true", help="run TEI hypothesis/synthesis stages")
    parser.add_argument("--critic", action="store_true", help="add adversarial revision on every cycle; requires --synthesize")
    parser.add_argument("--discover", action="store_true", help="let the agent generate and refine MyBase queries on every cycle")
    parser.add_argument("--max-cycles", type=int, default=1, help="bounded research/reflection cycles; never launches GPU work")
    parser.add_argument(
        "--experiment-result", type=Path, action="append", default=[],
        help="JSON/JSONL result from an explicitly authorized experiment; may be repeated",
    )
    parser.add_argument("--offline", action="store_true", help="reuse saved MyBase evidence without contacting the live endpoint")
    parser.add_argument("--reuse-evidence", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.critic and not args.synthesize:
        parser.error("--critic requires --synthesize")
    if args.max_cycles < 1:
        parser.error("--max-cycles must be >= 1")
    if args.max_cycles > 1 and not (args.synthesize and args.discover):
        parser.error("--max-cycles > 1 requires --synthesize and --discover")

    started = time.time()
    history, history_provenance = _read_history(args.tei_fork, args.mybase_root)
    receipt_inventory = _inventory_prior_receipts(args.tei_fork, args.mybase_root)
    previous_state = _load_previous_state(args.reuse_evidence)
    cached_evidence = _load_cached_evidence(args.reuse_evidence)
    experiment_feedback = _load_experiment_feedback(args.experiment_result)
    memory = TeiAgentMemory(args.memory_dir)
    prior_memory = memory.sync_prior_research(
        history_provenance, receipt_inventory, tei.ALREADY_TESTED,
    )
    imported_experiments = memory.ingest_experiment_feedback(experiment_feedback)
    evidence = list(cached_evidence)
    all_questions = _questions_in_state(previous_state)
    seen_questions = set(all_questions)
    previous_synthesis = previous_state.get("synthesis")
    if not isinstance(previous_synthesis, dict):
        previous_synthesis = None
    if previous_synthesis:
        bootstrap_synthesis = dict(previous_synthesis)
        bootstrap_synthesis["experiment_queue"] = list(previous_state.get("experiment_queue") or [])
        memory.record_synthesis(
            bootstrap_synthesis,
            source_cycle=f"bootstrap:{previous_state.get('created_utc', 'legacy-latest')}",
            bootstrap=True,
        )
    memory_orientation = memory.orientation()
    carry_questions = _followup_questions(previous_state.get("research_discovery"), previous_synthesis or {})
    cycles: list[dict[str, Any]] = []
    all_retrieval_errors: list[dict[str, str]] = []
    fresh_evidence_count = 0
    final_synthesis = previous_synthesis
    final_queue: list[dict[str, Any]] = []
    final_gate_decisions: list[dict[str, str]] = []
    stop_reason = "max_cycles_reached"
    backend = None if args.offline else create_backend("mybase", url=args.mybase_url)

    for cycle_index in range(1, args.max_cycles + 1):
        discovery = _discover(
            history, previous_synthesis, experiment_feedback, memory_orientation,
        ) if args.discover else None
        questions = _questions_from_discovery(
            discovery,
            additional=carry_questions,
            include_seeds=not bool(previous_state) and cycle_index == 1,
            seen=seen_questions,
        )
        if cycle_index > 1 and not questions and not experiment_feedback:
            stop_reason = "no_new_research_questions"
            break
        fresh_evidence: list[dict[str, Any]] = []
        retrieval_errors: list[dict[str, str]] = []
        if backend is not None and questions:
            fresh_evidence, retrieval_errors = _collect_evidence(
                backend, questions, args.max_hops, args.top_k,
            )
        evidence = _merge_evidence(evidence, fresh_evidence)
        if not evidence:
            raise RuntimeError("no MyBase evidence available: live retrieval failed and cache is empty")
        seen_questions.update(questions)
        all_questions.extend(questions)
        fresh_evidence_count += len(fresh_evidence)
        all_retrieval_errors.extend(retrieval_errors)

        synthesis = previous_synthesis
        queue: list[dict[str, Any]] = []
        gate_decisions: list[dict[str, str]] = []
        if args.synthesize:
            raw = _llm_post(
                [
                    {"role": "system", "content": tei.SYSTEM_PROMPT},
                    {"role": "user", "content": _build_prompt(
                        history, evidence, previous_synthesis, experiment_feedback,
                        memory_orientation,
                    )},
                ],
                max_tokens=7000,
                temperature=0.1,
                timeout=180,
                retries=2,
            )
            synthesis = _parse_json(raw)
            if args.critic:
                criticised = _llm_post(
                    [
                        {"role": "system", "content": tei.CRITIC_SYSTEM_PROMPT},
                        {"role": "user", "content": _critic_prompt(synthesis, evidence)},
                    ],
                    max_tokens=7000,
                    temperature=0.05,
                    timeout=180,
                    retries=2,
                )
                synthesis = _parse_json(criticised)
            queue, gate_decisions = _build_experiment_queue(synthesis, evidence)

        cycle = {
            "cycle": cycle_index,
            "research_discovery": discovery,
            "research_questions": questions,
            "fresh_evidence_count": len(fresh_evidence),
            "retrieval_errors": retrieval_errors,
            "synthesis": synthesis,
            "experiment_queue": queue,
            "gate_decisions": gate_decisions,
        }
        cycles.append(cycle)
        memory.record_cycle(cycle, run_id=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started)))
        memory_orientation = memory.orientation()
        final_synthesis = synthesis
        final_queue = queue
        final_gate_decisions = gate_decisions

        if not args.synthesize:
            stop_reason = "evidence_only_cycle_complete"
            break
        if args.offline:
            stop_reason = "offline_cache_cannot_answer_new_followups"
            break
        carry_questions = _followup_questions(discovery, synthesis or {})
        unseen_followups = [value for value in carry_questions if value not in seen_questions]
        if cycle_index >= args.max_cycles:
            stop_reason = "max_cycles_reached"
            break
        if not unseen_followups and not args.discover:
            stop_reason = "no_new_research_questions"
            break
        previous_synthesis = synthesis

    all_questions = list(dict.fromkeys(all_questions))
    result: dict[str, Any] = {
        "schema": "frankenstein-tei-research-v2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "objective": (
            "maximize end-to-end and effective-corpus embedding throughput; "
            f">={tei.TARGET_SPEEDUP:.1f}x research orientation (any measured improvement counts; acceptance/stop thresholds set by the project owner); "
            f"aspirational order-of-magnitude paths={tei.ASPIRATIONAL_SPEEDUPS}"
        ),
        "baseline": tei.BASELINE,
        "prior_research": {
            "documents": history_provenance,
            "machine_readable_receipts": receipt_inventory,
            "document_count": len(history_provenance),
            "receipt_count": len(receipt_inventory),
        },
        "persistent_memory": {
            "root": str(args.memory_dir),
            "prior_digest": prior_memory.get("digest"),
            "hypothesis_count": memory_orientation.get("counts", {}).get("hypotheses", 0),
            "experiment_count": memory_orientation.get("counts", {}).get("experiments", 0),
            "iteration_count": memory_orientation.get("counts", {}).get("iterations", 0),
            "compiled_truth_count": memory_orientation.get("counts", {}).get("compiled_truth", 0),
            "imported_experiments_this_run": imported_experiments,
        },
        "experiment_feedback": experiment_feedback,
        "cycles": cycles,
        "research_discovery": cycles[-1]["research_discovery"] if cycles else None,
        "research_questions": all_questions,
        "history_provenance": history_provenance,
        "mybase": {
            "url": args.mybase_url,
            "mode": "cached" if args.offline else "live+cached",
            "cached_evidence_count": len(cached_evidence),
            "fresh_evidence_count": fresh_evidence_count,
            "evidence_count": len(evidence),
            "retrieval_errors": all_retrieval_errors,
        },
        "evidence": _compact_evidence(evidence, limit=None),
        "synthesis": final_synthesis,
        "experiment_queue": final_queue,
        "gate_decisions": final_gate_decisions,
        "agent_loop": {
            "cycles_run": len(cycles),
            "stop_reason": stop_reason,
            "gpu_launched": False,
            "next_state": "awaiting_experiment_authorization" if final_queue else "research_followup_or_manual_review",
        },
        "llm_usage": get_token_summary() if args.synthesize or args.discover else "none (evidence-only)",
    }
    result["elapsed_seconds"] = round(time.time() - started, 3)
    _atomic_write(args.output, result)
    print(json.dumps({
        "output": str(args.output),
        "prior_documents": len(history_provenance),
        "prior_receipts": len(receipt_inventory),
        "cycles_run": len(cycles),
        "stop_reason": stop_reason,
        "evidence_count": len(evidence),
        "synthesized": bool(args.synthesize),
        "critic": bool(args.critic),
        "research_candidates": len((final_synthesis or {}).get("research_candidates", [])),
        "later_candidates": len((final_synthesis or {}).get("later_candidates", [])),
        "experiment_queue": len(final_queue),
        "llm_usage": result["llm_usage"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
