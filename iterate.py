#!/usr/bin/env python3
"""Autonomous iterative hypothesis loop with persistent research memory.

Remote GPU execution is decoupled from research loops: ``_run_remote_experiment``
no longer launches remote SSH jobs automatically; instead it
prepares a colab-A100 job contract (out_dir + manifest.json + gate.log +
summary.json) with mandatory session teardown, consistent with the local
colab-A100 contract, and records it as ``prepared_awaiting_manual_authorization``. A real run
happens only after explicit human authorization with a compute budget. Retrieval defaults to live MyBase.
"""
from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
from uuid import uuid4

from memory import ResearchMemory
from retrieval import MultiHopSearcher, create_backend
from review.peer_review import PeerReviewCoordinator, default_claude_agent, default_codex_agent


DEFAULT_FRESH_TOPICS = [
    "multi-token prediction for byte-level tiny language models",
    "modulewise ternary curriculum for tiny byte-level language models",
    "depth-conditioned looping transformer for tiny byte-level language models",
    "knowledge distillation for byte-level tiny language models under strict checkpoint limits",
    "tiny mixture of experts routing for byte-level tiny language models",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Autonomous iterative hypothesis loop with persistent research memory.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", action="store_true", help="Resume from the last active hypothesis in research_memory/.")
    mode.add_argument("--fresh", action="store_true", help="Ignore the active hypothesis and search for a new direction.")
    parser.add_argument("--memory-dir", default="research_memory")
    parser.add_argument("--backend", choices=("arxivgpt", "qdrant", "mybase", "combined"), default="mybase")
    parser.add_argument("--collection", default=os.getenv("ARXIV_COLLECTION", "arxiv_robotics"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-hops", type=int, default=3)
    parser.add_argument("--review-rounds", type=int, default=2)
    parser.add_argument("--codex-model", default="gpt-5.6-terra")
    parser.add_argument("--claude-model", default="gpt-5.6-terra")
    parser.add_argument("--seed-topic", action="append", dest="seed_topics", default=[])
    parser.add_argument("--max-iterations", type=int, default=12, help="Maximum autonomous research/train/evaluate cycles to run.")
    parser.add_argument("--ssh-host", default="", help="Deprecated: remote SSH runner disabled; job contracts only")
    parser.add_argument("--ssh-port", default="40000", help="RETIRED: kept for CLI compatibility")
    parser.add_argument("--ssh-key", default="", help="Deprecated: kept for CLI compatibility")
    parser.add_argument("--remote-runs-dir", default="auto_runs", help="Deprecated: kept for CLI compatibility")
    parser.add_argument("--remote-experiment-path", default="experiment.py", help="Deprecated: kept for CLI compatibility")
    parser.add_argument("--colab-contracts-dir", default="research_memory/tei/colab_contracts",
                        help="Where prepared colab-A100 job contracts are written (no launch)")
    parser.add_argument("--json-out", help="Optional path to write the iteration decision JSON.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    memory = ResearchMemory(args.memory_dir)
    searcher = MultiHopSearcher(
        backend=create_backend(args.backend, collection=args.collection),
        max_hops=args.max_hops,
        top_k_per_query=args.top_k,
    )
    # Remote SSH execution is disabled by default; experiments are staged as contracts awaiting manual authorization.
    remote_runner = None
    if args.ssh_host:
        print("WARNING: --ssh-host is deprecated; remote SSH execution is disabled.")

    decisions: List[Dict[str, Any]] = []
    for iteration_index in range(1, args.max_iterations + 1):
        force_fresh = bool(args.fresh and iteration_index == 1)
        active = None if force_fresh else memory.get_active_hypothesis()
        if force_fresh or active is None:
            decision = _start_new_direction(memory=memory, searcher=searcher, remote_runner=remote_runner, args=args, iteration_index=iteration_index)
        else:
            decision = _resume_active_hypothesis(
                memory=memory,
                searcher=searcher,
                remote_runner=remote_runner,
                active=active,
                args=args,
                iteration_index=iteration_index,
            )
        decisions.append(decision)
        if decision.get("terminal"):
            break

    final_payload = {
        "iterations_run": len(decisions),
        "decisions": decisions,
        "active_hypothesis": memory.get_active_hypothesis(),
    }
    rendered = json.dumps(final_payload, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _resume_active_hypothesis(
    memory: ResearchMemory,
    searcher: MultiHopSearcher,
    remote_runner: object | None,
    active: Mapping[str, Any],
    args: argparse.Namespace,
    iteration_index: int,
) -> Dict[str, Any]:
    question = _hypothesis_question(active)
    artifact_obj = searcher.search(question)
    artifact = artifact_obj.to_dict()
    assessment = _assess_hypothesis(active=active, artifact=artifact, memory=memory)

    if assessment["decision"] == "continue":
        experiment_plan = _build_improved_experiment_config(active=active, artifact=artifact, memory=memory)
    else:
        review_session = PeerReviewCoordinator(
            generator_agent=default_codex_agent(model=args.codex_model),
            reviewer_agent=default_claude_agent(model=args.claude_model),
            rounds=args.review_rounds,
        ).review(
            idea=active,
            literature_map=artifact,
            experiment_summary=_latest_experiment_summary(memory, active["hypothesis_id"]),
        )
        review_payload = review_session.to_dict()
        meta = review_payload.get("meta_review", {})
        if meta.get("decision") == "reject":
            rejected = memory.mark_hypothesis_rejected(
                active["hypothesis_id"],
                reason=_review_reason(meta),
                evidence={"assessment": assessment, "review": review_payload},
            )
            iteration = memory.record_iteration(
                {
                    "mode": "resume",
                    "iteration_index": iteration_index,
                    "hypothesis_id": active["hypothesis_id"],
                    "question": question,
                    "decision": "explore_new_direction",
                    "why": _review_reason(meta),
                    "what_changed": assessment["what_changed"],
                    "what_improved": [],
                    "literature_map": artifact,
                    "peer_review": review_payload,
                }
            )
            return {
                "decision": "explore_new_direction",
                "hypothesis": rejected,
                "assessment": assessment,
                "peer_review": review_payload,
                "iteration": iteration,
                "terminal": False,
            }
        experiment_plan = _build_repair_experiment_config(active=active, review_payload=review_payload, artifact=artifact)

    completed_experiment = _run_remote_experiment(
        memory=memory,
        remote_runner=remote_runner,
        hypothesis=active,
        experiment_plan=experiment_plan,
        args=args,
    )
    experiment_assessment = _assess_experiment_result(memory, active["hypothesis_id"], completed_experiment)
    updated = memory.update_hypothesis(
        active["hypothesis_id"],
        {
            "latest_literature_map": artifact,
            "last_assessment": assessment,
            "experiment_config": completed_experiment["config"],
            "last_experiment_id": completed_experiment["experiment_id"],
            "last_experiment_summary": completed_experiment["result_summary"],
            "latest_decision": experiment_assessment["decision"],
        },
    )
    iteration = memory.record_iteration(
        {
            "mode": "resume",
            "iteration_index": iteration_index,
            "hypothesis_id": active["hypothesis_id"],
            "question": question,
            "decision": experiment_assessment["decision"],
            "why": experiment_assessment["why"],
            "what_changed": assessment["what_changed"],
            "what_improved": assessment["what_improved"] + experiment_assessment["what_improved"],
            "literature_map": artifact,
            "experiment_id": completed_experiment["experiment_id"],
            "experiment_summary": completed_experiment["result_summary"],
            "experiment_assessment": experiment_assessment,
        }
    )
    if experiment_assessment["decision"] == "explore_new_direction":
        updated = memory.update_hypothesis(active["hypothesis_id"], {"status": "improved"})
    return {
        "decision": experiment_assessment["decision"],
        "hypothesis": updated,
        "assessment": assessment,
        "experiment": completed_experiment,
        "experiment_assessment": experiment_assessment,
        "iteration": iteration,
        "terminal": False,
    }


def _start_new_direction(
    memory: ResearchMemory,
    searcher: MultiHopSearcher,
    remote_runner: object | None,
    args: argparse.Namespace,
    iteration_index: int,
) -> Dict[str, Any]:
    topics = args.seed_topics or list(DEFAULT_FRESH_TOPICS)
    rejected_labels = memory.seen_rejection_labels()

    # Track recently tried hypothesis names to avoid repeating
    all_hypotheses = memory.list_hypotheses()
    recent_names = {h.get("name", "") for h in all_hypotheses[-10:]}  # last 10 hypotheses

    candidates: List[Dict[str, Any]] = []
    for topic in topics:
        artifact_obj = searcher.search(topic)
        artifact = artifact_obj.to_dict()
        candidate = _candidate_from_search(topic=topic, artifact=artifact, rejected_labels=rejected_labels, memory=memory)
        if candidate is not None:
            # Penalize candidates that match recently tried names
            if candidate["name"] in recent_names:
                candidate["score"] -= 0.5  # heavy penalty for repeating
            candidates.append(candidate)
    if not candidates:
        raise RuntimeError("No viable fresh hypotheses were generated.")

    candidates.sort(key=lambda item: item["score"], reverse=True)
    winner = candidates[0]
    hypothesis_payload = {
        "hypothesis_id": str(uuid4()),
        "rank": 1,
        "name": winner["name"],
        "title": winner["title"],
        "summary": winner["summary"],
        "origin": "fresh_search",
        "candidate_score": winner["score"],
        "latest_literature_map": winner["literature_map"],
        "evidence_snapshot": winner["evidence_snapshot"],
        "experiment_config": winner["experiment_config"]["config"],
        "selection_rationale": winner["selection_rationale"],
    }
    saved = memory.replace_active_hypothesis(hypothesis_payload)
    completed_experiment = _run_remote_experiment(
        memory=memory,
        remote_runner=remote_runner,
        hypothesis=saved,
        experiment_plan={**winner["experiment_config"], "hypothesis_id": saved["hypothesis_id"]},
        args=args,
    )
    experiment_assessment = _assess_experiment_result(memory, saved["hypothesis_id"], completed_experiment)
    saved = memory.update_hypothesis(
        saved["hypothesis_id"],
        {
            "last_experiment_id": completed_experiment["experiment_id"],
            "last_experiment_summary": completed_experiment["result_summary"],
            "latest_decision": experiment_assessment["decision"],
        },
    )
    iteration = memory.record_iteration(
        {
            "mode": "fresh",
            "iteration_index": iteration_index,
            "decision": experiment_assessment["decision"],
            "hypothesis_id": saved["hypothesis_id"],
            "question": winner["title"],
            "why": winner["selection_rationale"],
            "what_changed": [f"Activated {winner['name']} as the new lead hypothesis."],
            "what_improved": winner["what_improved"] + experiment_assessment["what_improved"],
            "candidates": [
                {
                    "name": candidate["name"],
                    "score": candidate["score"],
                    "selection_rationale": candidate["selection_rationale"],
                }
                for candidate in candidates
            ],
            "experiment_id": completed_experiment["experiment_id"],
            "experiment_summary": completed_experiment["result_summary"],
            "experiment_assessment": experiment_assessment,
        }
    )
    if experiment_assessment["decision"] == "explore_new_direction":
        saved = memory.update_hypothesis(saved["hypothesis_id"], {"status": "improved"})
    return {
        "decision": experiment_assessment["decision"],
        "hypothesis": saved,
        "candidate_rankings": [
            {
                "name": candidate["name"],
                "score": candidate["score"],
                "title": candidate["title"],
            }
            for candidate in candidates
        ],
        "experiment": completed_experiment,
        "experiment_assessment": experiment_assessment,
        "iteration": iteration,
        "terminal": False,
    }


def _run_remote_experiment(
    memory: ResearchMemory,
    remote_runner: object | None,
    hypothesis: Mapping[str, Any],
    experiment_plan: Mapping[str, Any],
    args: argparse.Namespace | None = None,
) -> Dict[str, Any]:
    """Prepare (never launch) a colab-A100 job contract for the hypothesis.

    Remote SSH runner is disabled by default, so this
    no longer SSH-launches anything. It writes the I3 colab-cycle contract
    (out_dir + manifest.json + gate.log + summary.json, mandatory teardown
    block) via ``tei_a100_executor.prepare_job`` with
    ``awaiting_manual_authorization`` and records it in research memory.
    """
    from tei_a100_executor import A100Job, prepare_job

    if remote_runner is not None:
        raise RuntimeError(
            "remote SSH execution is disabled; "
            "experiments are prepared as colab-A100 contracts only")
    contracts_dir = Path(getattr(args, "colab_contracts_dir", None) or "research_memory/tei/colab_contracts")
    prior = memory.latest_experiments_for_hypothesis(str(hypothesis["hypothesis_id"]))
    run_name = _build_run_name(memory=memory, hypothesis=hypothesis, config=experiment_plan.get("config", {}))
    out_dir = contracts_dir / run_name
    plan_config = dict(experiment_plan.get("config", {}) or {})
    job = A100Job(
        queue_id=f"iterate-{str(hypothesis['hypothesis_id'])[:8]}-{run_name}",
        revision=len(prior) + 1,
        family=str(hypothesis.get("name") or "iterate-hypothesis"),
        mechanism=str(experiment_plan.get("title") or hypothesis.get("summary") or ""),
        claim={
            "text": str(hypothesis.get("summary") or experiment_plan.get("title") or ""),
            "testable_prediction": "measured A100 gate decides; no claim without receipts",
            "metric": "useful_tokens_per_second",
        },
        command=str(plan_config.get("command") or "manual: run the prepared A100 gate contract on colab-a100"),
        inputs=[str(value) for value in plan_config.get("inputs", []) or []],
        budget_cu=float(plan_config.get("budget_cu") or 0.0),
        stop_condition=str(experiment_plan.get("stop_condition") or plan_config.get("stop_condition") or ""),
        quality_gate=str(experiment_plan.get("quality_gate") or ""),
        dry_run=False,
    )
    manifest = prepare_job(job, out_dir, dry_run=False)
    completed = {
        "experiment_id": str(uuid4()),
        "hypothesis_id": str(hypothesis["hypothesis_id"]),
        "run_name": run_name,
        "status": "prepared_awaiting_manual_authorization",
        "title": experiment_plan.get("title", job.family),
        "plan_kind": experiment_plan.get("kind"),
        "plan_rationale": experiment_plan.get("rationale", []),
        "literature_queries": experiment_plan.get("literature_queries", []),
        "ablations": experiment_plan.get("ablations", []),
        "metrics_to_watch": experiment_plan.get("metrics_to_watch", []),
        "contract_dir": str(out_dir),
        "contract_manifest_sha256": None,
        "launch_status": manifest["launch_status"],
        "teardown_required": manifest["teardown"]["steps"],
        "gpu_launched": False,
        "cu_spent": 0.0,
        "result_summary": {
            "score": None,
            "valid_submission": None,
            "verdict": "prepared_awaiting_manual_authorization",
            "contract_dir": str(out_dir),
        },
        "source": "colab-a100-cycle",
    }
    try:
        import hashlib
        completed["contract_manifest_sha256"] = hashlib.sha256(
            (out_dir / "manifest.json").read_bytes()).hexdigest()
    except OSError:
        pass
    return memory.record_experiment(completed)


def _assess_experiment_result(
    memory: ResearchMemory,
    hypothesis_id: str,
    experiment_record: Mapping[str, Any],
) -> Dict[str, Any]:
    completed_runs = [
        item
        for item in memory.latest_experiments_for_hypothesis(hypothesis_id)
        if item.get("status") == "completed"
    ]
    current = dict(experiment_record.get("result_summary") or {})
    current_score = current.get("score")
    current_valid = current.get("valid_submission")
    previous_scores = [
        item.get("result_summary", {}).get("score")
        for item in completed_runs
        if item.get("experiment_id") != experiment_record.get("experiment_id")
        and isinstance(item.get("result_summary", {}).get("score"), (int, float))
    ]
    previous_best = min(previous_scores) if previous_scores else None

    # GLOBAL best: compare against ALL experiments, not just this hypothesis
    all_experiments = memory.list_experiments()
    all_scores = [
        e.get("score_bpb")
        for e in all_experiments
        if isinstance(e.get("score_bpb"), (int, float))
    ]
    global_best = min(all_scores) if all_scores else None

    improved = isinstance(current_score, (int, float)) and (
        previous_best is None or float(current_score) < float(previous_best) - 0.003
    )
    badly_regressed = (
        isinstance(current_score, (int, float))
        and isinstance(previous_best, (int, float))
        and float(current_score) > float(previous_best) + 0.03
    )
    invalid = current_valid is not None and float(current_valid) < 1.0

    # Check if hypothesis is stuck: many runs without approaching global best
    hypothesis_run_count = len(completed_runs)
    far_from_global = (
        isinstance(current_score, (int, float))
        and isinstance(global_best, (int, float))
        and float(current_score) > float(global_best) * 1.2  # >20% worse than global best
    )
    stuck = far_from_global and hypothesis_run_count >= 5

    if invalid:
        decision = "repair_and_retry"
        why = "The latest run produced an invalid submission, so the next iteration should repair training stability."
        what_improved = ["A concrete failure case is now recorded in memory for targeted repair."]
    elif stuck:
        decision = "explore_new_direction"
        why = (
            f"Hypothesis is stuck: {hypothesis_run_count} runs, best {current_score:.4f} "
            f"but global best is {global_best:.4f} ({(current_score/global_best - 1)*100:.0f}% gap). "
            f"Time to try a fundamentally different approach."
        )
        what_improved = ["Identified a stuck hypothesis — freeing resources for more promising directions."]
    elif improved:
        decision = "improve_hypothesis"
        why = "The latest run improved the best score for this hypothesis, so the loop should continue exploiting it."
        what_improved = ["The latest training run improved the best recorded score for this hypothesis."]
    elif badly_regressed:
        decision = "explore_new_direction"
        why = "The latest run regressed materially against the best prior score, so exploration should branch out."
        what_improved = ["The current hypothesis now has a bounded negative result recorded in memory."]
    else:
        decision = "improve_hypothesis"
        why = "The run was valid but inconclusive, so the loop should keep refining rather than abandon the hypothesis."
        what_improved = ["The loop gained another completed training datapoint for this hypothesis."]

    return {
        "decision": decision,
        "why": why,
        "current_score": current_score,
        "current_valid_submission": current_valid,
        "previous_best_score": previous_best,
        "improved_over_previous_best": improved,
        "what_improved": what_improved,
    }


def _build_run_name(
    memory: ResearchMemory,
    hypothesis: Mapping[str, Any],
    config: Mapping[str, Any],
) -> str:
    previous_runs = memory.latest_experiments_for_hypothesis(str(hypothesis["hypothesis_id"]))
    iteration_index = len(previous_runs) + 1
    max_steps = int(config.get("max_steps", 0) or 0)
    if max_steps >= 400:
        prefix = "ultra_long"
    elif max_steps >= 300:
        prefix = "very_long"
    elif max_steps >= 200:
        prefix = "big_long"
    else:
        prefix = _slugify(str(hypothesis.get("name") or "remote_runner"))
    return f"{prefix}_i{iteration_index}"


def _assess_hypothesis(
    active: Mapping[str, Any],
    artifact: Mapping[str, Any],
    memory: ResearchMemory,
) -> Dict[str, Any]:
    old_map = dict(active.get("latest_literature_map") or {})
    old_ids = {paper.get("arxiv_id") for paper in old_map.get("papers", []) if paper.get("arxiv_id")}
    new_papers = [paper for paper in artifact.get("papers", []) if paper.get("arxiv_id") not in old_ids]
    novelty_risks = list(artifact.get("novelty_risks", []))
    contradictions = list(_artifact_contradictions(artifact))
    coverage = float(artifact.get("coverage_summary", {}).get("novelty_overlap", 0.0))
    rejected_overlap = _rejected_overlap_score(active, memory)

    concerns = len(novelty_risks) + len(contradictions)
    strong_support = len(new_papers) >= 2 or float(_coverage_mean(artifact)) >= 0.45
    looks_bad = concerns >= 3 or rejected_overlap >= 0.45 or coverage >= 0.8
    if looks_bad:
        decision = "review"
        why = "New evidence raised novelty or contradiction concerns that need adversarial review."
    elif strong_support:
        decision = "continue"
        why = "New evidence still supports the hypothesis and suggests concrete next ablations."
    else:
        decision = "review"
        why = "Coverage remains thin, so peer review should challenge assumptions before spending more runs."

    return {
        "decision": decision,
        "why": why,
        "new_paper_count": len(new_papers),
        "new_papers": new_papers[:10],
        "novelty_risks": novelty_risks,
        "contradictions": contradictions,
        "rejected_overlap_score": round(rejected_overlap, 3),
        "what_changed": _what_changed(active=active, artifact=artifact, new_papers=new_papers),
        "what_improved": _what_improved(artifact),
    }


def _build_improved_experiment_config(
    active: Mapping[str, Any],
    artifact: Mapping[str, Any],
    memory: ResearchMemory,
) -> Dict[str, Any]:
    previous_config = deepcopy(dict(active.get("experiment_config") or {}))
    previous_runs = memory.latest_experiments_for_hypothesis(str(active["hypothesis_id"]))
    config = deepcopy(previous_config)
    ablations: List[Dict[str, Any]] = []

    # Always ensure min steps from global best config
    config.setdefault("max_steps", 1300)
    config.setdefault("warmup_steps", 120)

    name = str(active.get("name", "")).lower()
    if "mtp" in name:
        config.setdefault("mtp_steps", 4)
        config.setdefault("mtp_weight", 0.2)
        config["mtp_steps"] = min(8, int(config["mtp_steps"]) + 1)
        config["mtp_weight"] = round(min(0.35, float(config["mtp_weight"]) + 0.05), 3)
        ablations = [
            {"mtp_steps": max(2, config["mtp_steps"] - 2), "mtp_weight": config["mtp_weight"]},
            {"mtp_steps": config["mtp_steps"], "mtp_weight": round(max(0.1, config["mtp_weight"] - 0.1), 3)},
        ]
    elif "ternary" in name or "quant" in name:
        config.setdefault("ternary_start_step", 80)
        config["ternary_start_step"] = max(40, int(config["ternary_start_step"]) - 5)
        ablations = [
            {"ternary_start_step": config["ternary_start_step"]},
            {"ternary_start_step": config["ternary_start_step"] + 10},
        ]
    else:
        config["max_steps"] = int(config["max_steps"]) + 50
        ablations = [{"max_steps": config["max_steps"]}, {"max_steps": config["max_steps"] + 50}]

    return {
        "hypothesis_id": active["hypothesis_id"],
        "status": "planned",
        "kind": "improved_experiment",
        "title": f"Iterate on {active.get('name')}",
        "config": config,
        "ablations": ablations,
        "metrics_to_watch": ["bpb", "valid", "train_stability", "wallclock_minutes"],
        "literature_queries": artifact.get("recommended_next_queries", []),
        "rationale": _compose_rationale(active, artifact, previous_runs),
    }


def _build_repair_experiment_config(
    active: Mapping[str, Any],
    review_payload: Mapping[str, Any],
    artifact: Mapping[str, Any],
) -> Dict[str, Any]:
    concerns = list(review_payload.get("meta_review", {}).get("recommended_actions", []))
    config = deepcopy(dict(active.get("experiment_config") or {}))
    config.setdefault("max_steps", 200)
    config.setdefault("warmup_steps", 20)
    config["max_steps"] = int(config["max_steps"]) + 10
    return {
        "hypothesis_id": active["hypothesis_id"],
        "status": "planned",
        "kind": "repair_experiment",
        "title": f"Repair plan for {active.get('name')}",
        "config": config,
        "ablations": [{"control": True}, {"stress_test": True}],
        "metrics_to_watch": ["bpb", "valid", "ablation_gap", "reproducibility"],
        "literature_queries": artifact.get("recommended_next_queries", []),
        "rationale": concerns or ["Resolve reviewer concerns before further escalation."],
    }


def _candidate_from_search(
    topic: str,
    artifact: Mapping[str, Any],
    rejected_labels: Sequence[str],
    memory: ResearchMemory,
) -> Dict[str, Any] | None:
    name = _slugify(topic)
    overlap_penalty = _text_overlap_penalty(topic, rejected_labels)
    prior_penalty = _penalty_from_experiments(memory, topic)
    score = (
        float(_coverage_mean(artifact))
        + 0.12 * min(4, len(artifact.get("papers", [])))
        + 0.1 * len(artifact.get("technique_families", []))
        - 0.25 * len(artifact.get("novelty_risks", []))
        - overlap_penalty
        - prior_penalty
    )
    if score <= 0:
        return None

    experiment_config = {
        "status": "planned",
        "kind": "fresh_hypothesis_experiment",
        "title": f"Probe {name}",
        "config": _default_config_for_topic(topic),
        "ablations": [{"baseline": True}, {"main_variant": True}],
        "metrics_to_watch": ["bpb", "valid", "train_stability"],
        "literature_queries": artifact.get("recommended_next_queries", []),
        "rationale": [
            f"Coverage mean={_coverage_mean(artifact):.3f}",
            f"Technique families={len(artifact.get('technique_families', []))}",
            f"Novelty risks={len(artifact.get('novelty_risks', []))}",
        ],
    }
    return {
        "name": name,
        "title": topic.strip().capitalize(),
        "summary": f"Fresh hypothesis generated from multi-hop search on '{topic}'.",
        "score": round(score, 3),
        "literature_map": artifact,
        "evidence_snapshot": artifact.get("papers", [])[:8],
        "selection_rationale": (
            f"Strong literature support with manageable novelty risk. "
            f"Overlap penalty={overlap_penalty:.3f}, prior penalty={prior_penalty:.3f}."
        ),
        "what_improved": _what_improved(artifact),
        "experiment_config": experiment_config,
    }


def _default_config_for_topic(topic: str) -> Dict[str, Any]:
    # Start from the global best config as a base — it's proven to work
    base = {
        "n_layer": 4, "n_unique_layers": 2, "n_embd": 384,
        "n_head": 6, "n_kv_head": 2, "n_experts": 2,
        "moe_hidden_dim": 1024, "max_steps": 1300, "warmup_steps": 120,
        "mtp_steps": 4, "mtp_weight": 0.2, "mtp_decay": 0.5,
        "ternary_start_step": 80, "muon_lr": 0.02, "adam_lr": 0.0003,
        "weight_decay": 0.04, "grad_clip": 0.6,
    }
    # Apply topic-specific modifications on top of the proven base
    lowered = topic.lower()
    if "multi-token" in lowered or "mtp" in lowered:
        base["mtp_steps"] = 6
        base["mtp_weight"] = 0.3
    elif "ternary" in lowered or "quant" in lowered:
        base["ternary_start_step"] = 60  # earlier quantization
    elif "loop" in lowered:
        base["loop_layers"] = True
        base["loop_repeats"] = 2
    elif "distill" in lowered:
        base["distill_weight"] = 0.3
    elif "expert" in lowered or "moe" in lowered:
        base["n_experts"] = 4
        base["moe_hidden_dim"] = 768
    return base


def _hypothesis_question(active: Mapping[str, Any]) -> str:
    title = str(active.get("title") or active.get("name") or "").strip()
    summary = str(active.get("summary") or "").strip()
    if summary and summary not in title:
        return f"{title}. {summary}"
    return title


def _latest_experiment_summary(memory: ResearchMemory, hypothesis_id: str) -> Mapping[str, Any] | None:
    experiments = memory.latest_experiments_for_hypothesis(hypothesis_id)
    completed = [item for item in experiments if item.get("status") == "completed"]
    return completed[-1] if completed else (experiments[-1] if experiments else None)


def _review_reason(meta_review: Mapping[str, Any]) -> str:
    actions = list(meta_review.get("recommended_actions", []))
    if actions:
        return actions[0]
    return f"Peer review decision: {meta_review.get('decision', 'revise')}."


def _coverage_mean(artifact: Mapping[str, Any]) -> float:
    summary = dict(artifact.get("coverage_summary") or {})
    if not summary:
        return 0.0
    return sum(float(value) for value in summary.values()) / len(summary)


def _artifact_contradictions(artifact: Mapping[str, Any]) -> Iterable[str]:
    for hop in artifact.get("hops", []):
        report = hop.get("coverage_report") or {}
        for contradiction in report.get("contradictions", []):
            yield contradiction


def _compose_rationale(
    active: Mapping[str, Any],
    artifact: Mapping[str, Any],
    previous_runs: Sequence[Mapping[str, Any]],
) -> List[str]:
    rationale = [
        f"Continuing {active.get('name')} with {len(artifact.get('papers', []))} retrieved papers in memory.",
        f"Coverage mean is {_coverage_mean(artifact):.3f}.",
    ]
    if previous_runs:
        rationale.append(f"There are {len(previous_runs)} prior experiment records for this hypothesis.")
    rationale.extend(_what_improved(artifact))
    return rationale[:6]


def _what_changed(
    active: Mapping[str, Any],
    artifact: Mapping[str, Any],
    new_papers: Sequence[Mapping[str, Any]],
) -> List[str]:
    changes: List[str] = []
    if new_papers:
        changes.append(f"Retrieved {len(new_papers)} papers not present in the previous evidence snapshot.")
    previous_queries = active.get("latest_literature_map", {}).get("recommended_next_queries", [])
    current_queries = artifact.get("recommended_next_queries", [])
    if current_queries != previous_queries:
        changes.append("Follow-up search recommendations changed.")
    if artifact.get("novelty_risks"):
        changes.append(f"Novelty risks now total {len(artifact.get('novelty_risks', []))}.")
    return changes or ["No major literature shift was detected."]


def _what_improved(artifact: Mapping[str, Any]) -> List[str]:
    improvements: List[str] = []
    families = artifact.get("technique_families", [])
    if families:
        improvements.append("Technique families now cover: " + ", ".join(families[:4]) + ".")
    if artifact.get("recommended_next_queries"):
        improvements.append("Search produced concrete next queries for the next ablation pass.")
    if float(_coverage_mean(artifact)) >= 0.45:
        improvements.append("Overall coverage is broad enough to justify another bounded experiment.")
    return improvements or ["No clear improvement signal yet."]


def _rejected_overlap_score(active: Mapping[str, Any], memory: ResearchMemory) -> float:
    text = f"{active.get('name', '')} {active.get('title', '')} {active.get('summary', '')}"
    return _text_overlap_penalty(text, memory.seen_rejection_labels())


def _text_overlap_penalty(text: str, rejected_labels: Sequence[str]) -> float:
    tokens = set(_tokenize(text))
    if not tokens:
        return 0.0
    best = 0.0
    for label in rejected_labels:
        label_tokens = set(_tokenize(label))
        if not label_tokens:
            continue
        overlap = len(tokens & label_tokens) / max(1, len(tokens | label_tokens))
        best = max(best, overlap)
    return round(best, 3)


def _penalty_from_experiments(memory: ResearchMemory, topic: str) -> float:
    tokens = set(_tokenize(topic))
    penalty = 0.0
    for experiment in memory.list_experiments():
        description = json.dumps(experiment, sort_keys=True)
        overlap = len(tokens & set(_tokenize(description))) / max(1, len(tokens or {""}))
        if overlap >= 0.5:
            penalty = max(penalty, 0.2)
    return penalty


def _slugify(text: str) -> str:
    tokens = _tokenize(text)
    return "_".join(tokens[:6]) or "candidate_hypothesis"


def _tokenize(text: str) -> List[str]:
    return [token for token in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if len(token) > 2]


if __name__ == "__main__":
    main()
