from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class SearchResult:
    query: str
    backend: str
    papers: List[Dict[str, Any]]
    reported_count: int = 0
    collection: str | None = None
    raw_output: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    arxiv_id: str
    title: str
    score: float
    source_query: str
    hop: int
    published: str | None = None
    url: str | None = None
    abstract: str | None = None
    technique_families: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CoverageReport:
    question: str
    coverage_score: float
    dimension_scores: Dict[str, float]
    supported_dimensions: List[str]
    missing_dimensions: List[str]
    gaps: List[str]
    contradictions: List[str]
    novelty_risks: List[str]
    recommended_next_queries: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
