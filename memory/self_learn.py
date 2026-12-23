#!/usr/bin/env python3
"""
Self-learning module for Frankenstein research agent.

Three mechanisms inspired by Hermes Agent + gbrain:
1. Skill extraction — learn which search strategies work
2. Knowledge compilation — maintain compiled truth per technique
3. Consolidation (dream cycle) — periodic meta-learning across all memory
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

MEMORY_DIR = Path(os.environ.get("FRANKENSTEIN_MEMORY", "research_memory"))
SKILLS_DIR = MEMORY_DIR / "skills"
KNOWLEDGE_DIR = MEMORY_DIR / "knowledge"
META_FILE = MEMORY_DIR / "meta_learning.jsonl"


def _ensure_dirs():
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)


def _ts():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    items = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return items


def _append_jsonl(path: Path, record: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ─── 1. SKILL EXTRACTION ───────────────────────────────────────

SEARCH_SKILLS_FILE = SKILLS_DIR / "search_strategies.jsonl"
REVIEW_SKILLS_FILE = SKILLS_DIR / "review_heuristics.jsonl"
EXPERIMENT_SKILLS_FILE = SKILLS_DIR / "experiment_configs.jsonl"


def extract_skills(run_record: Dict) -> Dict[str, Any]:
    """Extract reusable patterns from a single pipeline run result.

    Called after Step 11 (per-submission analysis).
    Analyzes what worked/didn't and saves as a skill.
    """
    _ensure_dirs()
    skills_extracted = {}

    # Search strategy skill
    search_skill = _extract_search_skill(run_record)
    if search_skill:
        _append_jsonl(SEARCH_SKILLS_FILE, search_skill)
        skills_extracted["search"] = search_skill

    # Review heuristic skill
    review_skill = _extract_review_skill(run_record)
    if review_skill:
        _append_jsonl(REVIEW_SKILLS_FILE, review_skill)
        skills_extracted["review"] = review_skill

    return skills_extracted


def _extract_search_skill(record: Dict) -> Optional[Dict]:
    """Learn which search queries produced useful papers."""
    focused = record.get("focused_papers", [])
    if not focused:
        return None

    # Count papers with abstracts (= actually found relevant content)
    papers_with_content = 0
    for p in focused:
        if isinstance(p, dict) and p.get("abstract"):
            papers_with_content += 1
        elif isinstance(p, str) and len(p) > 20:
            papers_with_content += 1

    # Legacy runs wrote ``query_bundle`` while this extractor expected
    # ``search_queries``. Accept both so no skill record is silently dropped.
    search_queries = record.get("search_queries") or record.get("query_bundle") or []
    submission = record.get("submission", "unknown")
    hops = record.get("search_hops", 0)

    if not search_queries:
        return None

    return {
        "timestamp": _ts(),
        "submission": submission,
        "queries": search_queries[:10],
        "papers_found": len(focused),
        "papers_with_content": papers_with_content,
        "hops_used": hops,
        "quality": "good" if papers_with_content >= 3 else "weak",
    }


def _extract_review_skill(record: Dict) -> Optional[Dict]:
    """Learn patterns from critique outcomes."""
    critique = record.get("critique", "")
    idea_pack = record.get("idea_pack", "")
    if not critique:
        return None

    # Parse critique for rejection/acceptance signals
    critique_lower = critique.lower()
    rejected = any(w in critique_lower for w in ["reject", "not viable", "too risky", "will not work"])
    high_confidence = any(w in critique_lower for w in ["strong evidence", "well-supported", "high confidence"])

    return {
        "timestamp": _ts(),
        "submission": record.get("submission", "unknown"),
        "rejected": rejected,
        "high_confidence": high_confidence,
        "critique_length": len(critique),
        "idea_type": _detect_idea_type(idea_pack),
    }


def _detect_idea_type(idea_pack: str) -> str:
    """Detect dominant idea type from idea pack."""
    if not idea_pack:
        return "unknown"
    lower = idea_pack.lower()
    if "moonshot" in lower:
        return "moonshot"
    if "bold" in lower:
        return "bold"
    return "safe"


# ─── 2. KNOWLEDGE COMPILATION ──────────────────────────────────

def update_knowledge(technique: str, new_evidence: str, source: str = "pipeline"):
    """Update compiled truth for a technique with new evidence.

    Compiled truth gets rewritten. Timeline gets appended.
    Inspired by gbrain's compiled_truth + timeline pattern.
    """
    _ensure_dirs()
    slug = re.sub(r"[^a-z0-9_]", "_", technique.lower().strip())
    filepath = KNOWLEDGE_DIR / f"{slug}.md"

    if filepath.exists():
        content = filepath.read_text()
        # Parse existing: split at "## Timeline"
        if "## Timeline" in content:
            parts = content.split("## Timeline", 1)
            compiled = parts[0].strip()
            timeline = parts[1].strip()
        else:
            compiled = content.strip()
            timeline = ""
    else:
        compiled = f"## {technique}\n\nNo compiled truth yet."
        timeline = ""

    # Append to timeline (immutable)
    timeline_entry = f"\n- {_ts()} | {new_evidence[:500]} [Source: {source}]"
    timeline += timeline_entry

    # Write back (compiled truth stays as-is until consolidation rewrites it)
    with open(filepath, "w") as f:
        f.write(compiled + "\n\n## Timeline\n" + timeline + "\n")


def update_knowledge_from_record(record: Dict):
    """Extract technique mentions from a pipeline run and update knowledge."""
    _ensure_dirs()

    # Extract from mechanism bank
    mech_bank = record.get("mechanism_bank", "")
    if not mech_bank:
        return

    submission = record.get("submission", "unknown")
    bpb = record.get("bpb", "?")

    # Common technique keywords to track
    techniques = [
        "quantization", "pruning", "distillation", "weight_sharing",
        "moe", "attention", "embedding", "optimizer", "curriculum",
        "test_time_training", "compression", "ema",
    ]

    mech_lower = mech_bank.lower()
    for tech in techniques:
        if tech.replace("_", " ") in mech_lower or tech in mech_lower:
            evidence = f"Mentioned in {submission} (BPB={bpb}): {mech_bank[:200]}"
            update_knowledge(tech, evidence, source=f"run/{submission}")


# ─── 3. CONSOLIDATION (DREAM CYCLE) ───────────────────────────

def load_skills() -> Dict[str, List[Dict]]:
    """Load all accumulated skills for injection into pipeline.

    Called before Step 1 to inform search strategy.
    """
    _ensure_dirs()
    return {
        "search": _load_jsonl(SEARCH_SKILLS_FILE),
        "review": _load_jsonl(REVIEW_SKILLS_FILE),
        "experiment": _load_jsonl(EXPERIMENT_SKILLS_FILE),
    }


def get_proven_queries(topic: str = "") -> List[str]:
    """Get search queries that worked well in past runs.

    Returns queries from skills marked as 'good' quality.
    Optionally filtered by topic similarity.
    """
    skills = _load_jsonl(SEARCH_SKILLS_FILE)
    good_queries = []
    for skill in skills:
        if skill.get("quality") == "good":
            for q in skill.get("queries", []):
                if q and q not in good_queries:
                    if not topic or any(w in q.lower() for w in topic.lower().split()):
                        good_queries.append(q)
    return good_queries[:20]


def get_rejection_patterns() -> List[str]:
    """Get patterns that led to critique rejection — avoid repeating."""
    skills = _load_jsonl(REVIEW_SKILLS_FILE)
    patterns = []
    for skill in skills:
        if skill.get("rejected"):
            sub = skill.get("submission", "")
            idea_type = skill.get("idea_type", "")
            if sub:
                patterns.append(f"{sub}:{idea_type}")
    return patterns


def consolidate(llm_func=None):
    """Dream cycle: consolidate all memory, update compiled truths.

    Called after Step 15 or periodically.
    If llm_func is provided, uses it to rewrite compiled truths.
    Otherwise just collects stats.

    Args:
        llm_func: Optional callable(messages, max_tokens) -> str
    """
    _ensure_dirs()
    stats = {
        "timestamp": _ts(),
        "knowledge_files": 0,
        "stale_files": [],
        "skills_count": {
            "search": len(_load_jsonl(SEARCH_SKILLS_FILE)),
            "review": len(_load_jsonl(REVIEW_SKILLS_FILE)),
            "experiment": len(_load_jsonl(EXPERIMENT_SKILLS_FILE)),
        },
        "technique_mentions": {},
    }

    # Scan knowledge files
    for md_file in KNOWLEDGE_DIR.glob("*.md"):
        stats["knowledge_files"] += 1
        content = md_file.read_text()
        technique = md_file.stem.replace("_", " ")

        # Count timeline entries
        timeline_entries = content.count("\n- 20")
        stats["technique_mentions"][technique] = timeline_entries

        # Check if compiled truth is stale (no "Compiled Truth" marker or just default)
        is_stale = "No compiled truth yet" in content or timeline_entries >= 3

        if is_stale and llm_func:
            stats["stale_files"].append(str(md_file))
            _rewrite_compiled_truth(md_file, technique, content, llm_func)

    # Log consolidation
    _append_jsonl(META_FILE, stats)
    return stats


def _rewrite_compiled_truth(filepath: Path, technique: str, content: str, llm_func):
    """Use LLM to rewrite compiled truth from timeline evidence."""
    # Extract timeline
    if "## Timeline" in content:
        timeline = content.split("## Timeline", 1)[1].strip()
    else:
        return

    if len(timeline) < 50:
        return

    prompt = f"""Based on these research observations about '{technique}', write a concise compiled truth summary.

TIMELINE EVIDENCE:
{timeline[:3000]}

Write 3-5 sentences summarizing: what works, what does not, and the key
mechanisms. Use only numbers present in the timeline; never invent a metric.
Start with the most important finding."""

    try:
        new_truth = llm_func(
            [{"role": "user", "content": prompt}],
            max_tokens=500,
        )
        if new_truth and len(new_truth) > 30:
            new_content = f"## {technique}\n\n{new_truth}\n\n## Timeline\n{timeline}\n"
            filepath.write_text(new_content)
    except Exception:
        pass  # Don't break pipeline on consolidation failure


def get_knowledge_summary() -> str:
    """Get a brief summary of all compiled knowledge for injection into prompts."""
    _ensure_dirs()
    summaries = []
    for md_file in sorted(KNOWLEDGE_DIR.glob("*.md")):
        content = md_file.read_text()
        technique = md_file.stem.replace("_", " ")
        # Get compiled truth (everything before ## Timeline)
        if "## Timeline" in content:
            compiled = content.split("## Timeline")[0].strip()
        else:
            compiled = content.strip()
        # Skip default/empty
        if "No compiled truth yet" in compiled:
            continue
        # Take first 200 chars of compiled truth
        text = compiled.replace(f"## {technique}", "").strip()[:200]
        if text:
            summaries.append(f"[{technique}] {text}")
    return "\n".join(summaries[:15]) if summaries else ""
