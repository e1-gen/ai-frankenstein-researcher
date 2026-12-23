#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from memory import ResearchMemory


DEFAULT_HYPOTHESES = [
    {
        "rank": 1,
        "name": "mtp_byte_objective",
        "title": "Multi-token prediction for byte-level tiny language models",
        "summary": "Use a multi-token prediction auxiliary objective to improve BPB under the tiny byte-level budget.",
        "experiment_config": {"mtp_steps": 4, "mtp_weight": 0.2},
        "status": "active",
        "source": "repo fallback from auto_researcher.py / WORKLOG.md",
    },
    {
        "rank": 2,
        "name": "modulewise_ternary_curriculum",
        "title": "Modulewise ternary curriculum for tiny byte-level language models",
        "summary": "Stage ternary quantization later in training to stabilize low-bit optimization.",
        "experiment_config": {"ternary_start_step": 20, "mtp_steps": 0},
        "status": "improved",
        "source": "repo fallback from auto_researcher.py",
    },
    {
        "rank": 3,
        "name": "depth_conditioned_looping",
        "title": "Depth-conditioned looping transformer for tiny byte-level language models",
        "summary": "Reuse layers with depth-conditioned control to trade parameters for extra effective depth.",
        "experiment_config": {"loop_layers": True, "loop_repeats": 2},
        "status": "improved",
        "source": "repo fallback from WORKLOG.md",
    },
    {
        "rank": 4,
        "name": "knowledge_distillation_byte_tiny",
        "title": "Knowledge distillation for byte-level tiny language models",
        "summary": "Transfer signal from a stronger teacher while keeping the final checkpoint tiny.",
        "experiment_config": {"distill_weight": 0.3, "teacher": "external_teacher"},
        "status": "improved",
        "source": "repo fallback from WORKLOG.md",
    },
    {
        "rank": 5,
        "name": "tiny_moe_routing",
        "title": "Tiny MoE routing for byte-level tiny language models",
        "summary": "Use sparse routing carefully enough that gains exceed routing overhead in the tiny regime.",
        "experiment_config": {"num_experts": 2, "router_capacity_factor": 1.25},
        "status": "improved",
        "source": "repo fallback from auto_researcher_v2.py",
    },
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Seed persistent research memory from markdown strategy notes.")
    parser.add_argument("--memory-dir", default="research_memory")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--force", action="store_true", help="Append seed records even if memory already contains data.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    repo_root = Path(args.repo_root).resolve()
    memory = ResearchMemory(args.memory_dir)

    if not args.force and any(
        path.stat().st_size > 0
        for path in (
            memory.hypotheses_path,
            memory.experiments_path,
            memory.rejected_ideas_path,
            memory.iterations_path,
        )
    ):
        raise SystemExit("research_memory already contains data. Use --force to seed again.")

    seed_report = seed_memory(repo_root=repo_root, memory=memory)
    print(json.dumps(seed_report, indent=2))


def seed_memory(repo_root: Path, memory: ResearchMemory) -> Dict[str, Any]:
    strategy_path = repo_root / "FINAL_STRATEGY.md"
    research_paths = sorted(repo_root.glob("RESEARCH_*.md"))
    parsed_hypotheses = parse_ranked_hypotheses(strategy_path) if strategy_path.exists() else []
    if not parsed_hypotheses:
        parsed_hypotheses = [dict(item) for item in DEFAULT_HYPOTHESES]

    novelty_entries: List[Dict[str, Any]] = []
    experiment_entries: List[Dict[str, Any]] = []
    for path in research_paths:
        novelty_entries.extend(parse_novelty_checks(path))
        experiment_entries.extend(parse_experiment_configs(path))

    if not research_paths:
        fallback_iteration = {
            "mode": "seed",
            "summary": "Seeded memory from repo fallbacks because FINAL_STRATEGY.md / RESEARCH_*.md were absent.",
            "source_files": ["WORKLOG.md", "auto_researcher.py", "auto_researcher_v2.py"],
            "changes": ["Inserted default ranked hypotheses inferred from the repo."],
        }
    else:
        fallback_iteration = {
            "mode": "seed",
            "summary": "Seeded memory from strategy and research markdown files.",
            "source_files": [str(strategy_path)] + [str(path) for path in research_paths],
            "changes": ["Imported ranked hypotheses, novelty notes, and experiment configs."],
        }

    saved_hypotheses: List[Dict[str, Any]] = []
    for item in parsed_hypotheses:
        payload = {
            "rank": item["rank"],
            "name": item["name"],
            "title": item["title"],
            "summary": item.get("summary", item["title"]),
            "source": item.get("source", str(strategy_path) if strategy_path.exists() else "fallback"),
            "experiment_config": item.get("experiment_config", {}),
            "novelty_notes": [entry for entry in novelty_entries if entry.get("hypothesis_name") == item["name"]],
        }
        saved_hypotheses.append(memory.save_hypothesis(payload, status=item.get("status", "improved")))

    for entry in experiment_entries:
        hypothesis = _find_hypothesis(saved_hypotheses, entry.get("hypothesis_name"))
        payload = dict(entry)
        if hypothesis:
            payload["hypothesis_id"] = hypothesis["hypothesis_id"]
        memory.record_experiment(payload)

    memory.record_iteration(
        {
            **fallback_iteration,
            "imported_hypotheses": len(saved_hypotheses),
            "imported_experiments": len(experiment_entries),
            "imported_novelty_checks": len(novelty_entries),
        }
    )
    return {
        "memory_dir": str(memory.root_dir),
        "source_strategy": str(strategy_path) if strategy_path.exists() else None,
        "source_research_files": [str(path) for path in research_paths],
        "imported_hypotheses": saved_hypotheses,
        "imported_experiments": experiment_entries,
        "imported_novelty_checks": novelty_entries,
    }


def parse_ranked_hypotheses(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    hypotheses: List[Dict[str, Any]] = []
    for line in text.splitlines():
        match = re.match(r"^\s*(\d+)[).:\-]\s*`?([a-z0-9_]+)`?\s*[-–:]\s*(.+)$", line, flags=re.IGNORECASE)
        if not match:
            continue
        rank = int(match.group(1))
        name = match.group(2).strip().lower()
        title = match.group(3).strip()
        hypotheses.append(
            {
                "rank": rank,
                "name": name,
                "title": title,
                "summary": title,
                "status": "active" if rank == 1 else "improved",
                "source": str(path),
                "experiment_config": guess_experiment_config(name, title),
            }
        )
    return hypotheses[:5]


def parse_novelty_checks(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    entries: List[Dict[str, Any]] = []
    for block in _json_blocks(text):
        if "Novelty" not in block and "novelty" not in block:
            continue
        name = str(block.get("Name") or block.get("name") or "").strip().lower()
        entries.append(
            {
                "hypothesis_name": name,
                "novelty": block.get("Novelty", block.get("novelty")),
                "interestingness": block.get("Interestingness", block.get("interestingness")),
                "feasibility": block.get("Feasibility", block.get("feasibility")),
                "source_file": str(path),
            }
        )
    return entries


def parse_experiment_configs(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    experiments: List[Dict[str, Any]] = []
    for block in _json_blocks(text):
        name = str(block.get("Name") or block.get("name") or "").strip().lower()
        experiment = block.get("Experiment", block.get("experiment"))
        if not name and not experiment:
            continue
        experiments.append(
            {
                "hypothesis_name": name,
                "source_file": str(path),
                "config": guess_experiment_config(name, str(block.get("Title") or name)),
                "description": experiment,
            }
        )
    return experiments


def guess_experiment_config(name: str, title: str) -> Dict[str, Any]:
    lowered = f"{name} {title}".lower()
    if "mtp" in lowered or "multi-token" in lowered:
        return {"mtp_steps": 4, "mtp_weight": 0.2}
    if "ternary" in lowered or "quant" in lowered:
        return {"ternary_start_step": 20, "mtp_steps": 0}
    if "loop" in lowered or "depth" in lowered:
        return {"loop_layers": True, "loop_repeats": 2}
    if "distill" in lowered:
        return {"distill_weight": 0.3}
    if "moe" in lowered or "expert" in lowered:
        return {"num_experts": 2, "router_capacity_factor": 1.25}
    return {}


def _json_blocks(text: str) -> Iterable[Dict[str, Any]]:
    for match in re.finditer(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        try:
            yield json.loads(match.group(1))
        except json.JSONDecodeError:
            continue


def _find_hypothesis(hypotheses: Sequence[Dict[str, Any]], name: str | None) -> Dict[str, Any] | None:
    if not name:
        return None
    normalized = name.lower()
    for hypothesis in hypotheses:
        if str(hypothesis.get("name", "")).lower() == normalized:
            return hypothesis
    return None


if __name__ == "__main__":
    main()
