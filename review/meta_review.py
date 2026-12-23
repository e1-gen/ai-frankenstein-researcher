from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping


@dataclass
class MetaReview:
    decision: str
    consensus_level: str
    reviewer_decisions: Dict[str, str]
    average_score: float | None
    shared_concerns: List[str] = field(default_factory=list)
    unique_concerns: Dict[str, List[str]] = field(default_factory=dict)
    recommended_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def aggregate_reviews(reviews: Iterable[Mapping[str, Any]]) -> MetaReview:
    review_list = list(reviews)
    decisions = {
        str(review.get("reviewer", f"reviewer_{idx + 1}")): str(review.get("decision", "revise")).lower()
        for idx, review in enumerate(review_list)
    }
    concerns_map = {
        reviewer: _normalize_list(review_list[idx].get("concerns") or review_list[idx].get("weaknesses") or [])
        for idx, reviewer in enumerate(decisions)
    }
    scores = [float(review["score"]) for review in review_list if str(review.get("score", "")).strip()]
    accept_votes = sum(1 for value in decisions.values() if value in {"accept", "approve", "pass"})
    reject_votes = sum(1 for value in decisions.values() if value in {"reject", "fail"})

    if accept_votes > reject_votes:
        decision = "accept"
    elif reject_votes > accept_votes:
        decision = "reject"
    else:
        decision = "revise"

    shared_concerns = _shared_items(concerns_map.values())
    consensus_level = "high" if len(set(decisions.values())) == 1 else "medium" if len(set(decisions.values())) == 2 else "low"
    recommended_actions = shared_concerns[:5] or [
        "Resolve reviewer disagreements before the next experiment iteration."
    ]
    return MetaReview(
        decision=decision,
        consensus_level=consensus_level,
        reviewer_decisions=decisions,
        average_score=round(mean(scores), 3) if scores else None,
        shared_concerns=shared_concerns,
        unique_concerns=concerns_map,
        recommended_actions=recommended_actions,
    )


def _normalize_list(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _shared_items(groups: Iterable[List[str]]) -> List[str]:
    normalized_groups = [set(items) for items in groups if items]
    if not normalized_groups:
        return []
    shared = set.intersection(*normalized_groups)
    return sorted(shared)
