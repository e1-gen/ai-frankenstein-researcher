from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

from .backends import RetrievalBackend
from .reflection import ReflectionEngine
from .types import CoverageReport, Evidence, SearchResult


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "using", "what",
    "which", "with", "under", "into", "via", "their", "our",
}


@dataclass
class SearchHop:
    hop: int
    queries: List[str]
    search_results: List[Dict[str, Any]]
    new_papers: int
    new_paper_ids: List[str]
    insights: List[str]
    gaps: List[str]
    follow_up_queries: List[str]
    coverage_report: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiHopSearchArtifact:
    question: str
    backend: str
    max_hops: int
    top_k_per_query: int
    hops: List[SearchHop] = field(default_factory=list)
    papers: List[Dict[str, Any]] = field(default_factory=list)
    evidences: List[Dict[str, Any]] = field(default_factory=list)
    technique_families: List[str] = field(default_factory=list)
    failure_modes: List[str] = field(default_factory=list)
    novelty_risks: List[str] = field(default_factory=list)
    coverage_summary: Dict[str, float] = field(default_factory=dict)
    recommended_next_queries: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "backend": self.backend,
            "max_hops": self.max_hops,
            "top_k_per_query": self.top_k_per_query,
            "hops": [hop.to_dict() for hop in self.hops],
            "papers": self.papers,
            "evidences": self.evidences,
            "technique_families": self.technique_families,
            "failure_modes": self.failure_modes,
            "novelty_risks": self.novelty_risks,
            "coverage_summary": self.coverage_summary,
            "recommended_next_queries": self.recommended_next_queries,
        }


class MultiHopSearcher:
    def __init__(
        self,
        backend: RetrievalBackend,
        max_hops: int = 3,
        top_k_per_query: int = 5,
        max_queries_per_hop: int = 5,
        query_planner: Callable[[str, Mapping[str, Any], str | None], List[str]] | None = None,
        planner_model: str | None = None,
        reflection_engine: ReflectionEngine | None = None,
    ) -> None:
        self.backend = backend
        self.max_hops = max_hops
        self.top_k_per_query = top_k_per_query
        self.max_queries_per_hop = max_queries_per_hop
        self.query_planner = query_planner
        self.planner_model = planner_model
        self.reflection = reflection_engine or ReflectionEngine()

    def search(self, question: str) -> MultiHopSearchArtifact:
        question = question.strip()
        if not question:
            raise ValueError("question must be non-empty")

        queries = self._decompose_question(question=question, context={})
        evidence_by_id: Dict[str, Evidence] = {}
        artifact = MultiHopSearchArtifact(
            question=question,
            backend=type(self.backend).__name__,
            max_hops=self.max_hops,
            top_k_per_query=self.top_k_per_query,
        )

        for hop_idx in range(1, self.max_hops + 1):
            hop_results: List[SearchResult] = [self.backend.search(query=query, top_k=self.top_k_per_query) for query in queries]
            previous_ids = set(evidence_by_id)
            self._ingest_results(hop_idx, hop_results, evidence_by_id)
            current_evidences = sorted(evidence_by_id.values(), key=lambda item: (-item.score, item.title))
            coverage = self.reflection.summarize_evidence(question, current_evidences)
            techniques = self.reflection.detect_technique_families(current_evidences)
            follow_up_queries = self._generate_follow_up_queries(question, coverage, current_evidences)
            new_ids = sorted(set(evidence_by_id) - previous_ids)

            artifact.hops.append(
                SearchHop(
                    hop=hop_idx,
                    queries=list(queries),
                    search_results=[result.to_dict() for result in hop_results],
                    new_papers=len(new_ids),
                    new_paper_ids=new_ids,
                    insights=self._derive_insights(question, current_evidences, techniques, coverage),
                    gaps=list(coverage.gaps),
                    follow_up_queries=follow_up_queries,
                    coverage_report=coverage.to_dict(),
                )
            )
            artifact.recommended_next_queries = follow_up_queries

            if not new_ids or not follow_up_queries or coverage.coverage_score >= 0.85:
                break
            queries = follow_up_queries

        final_evidences = sorted(evidence_by_id.values(), key=lambda item: (-item.score, item.title))
        final_coverage = self.reflection.summarize_evidence(question, final_evidences)
        technique_families = self.reflection.detect_technique_families(final_evidences)

        artifact.evidences = [item.to_dict() for item in final_evidences]
        artifact.papers = [self._evidence_to_paper(item) for item in final_evidences]
        artifact.technique_families = technique_families
        artifact.failure_modes = self.reflection.derive_failure_modes(technique_families, final_coverage)
        artifact.novelty_risks = final_coverage.novelty_risks
        artifact.coverage_summary = final_coverage.dimension_scores
        artifact.recommended_next_queries = final_coverage.recommended_next_queries
        return artifact

    def _decompose_question(self, question: str, context: Mapping[str, Any]) -> List[str]:
        if self.query_planner is not None:
            planned = self.query_planner(question, context, self.planner_model)
            if planned:
                return _unique(planned)[: self.max_queries_per_hop]

        lower = question.lower()
        keywords = _keyword_candidates(question)
        decomposed = [
            question,
            f"{question} prior work",
            f"{question} failure modes",
        ]
        if any(token in lower for token in ("tiny", "small", "parameter", "16 mb", "compression")):
            decomposed.append(f"{question} tiny language model compression")
        if any(token in lower for token in ("train", "training", "10 minute", "efficiency", "budget")):
            decomposed.append(f"{question} efficient training optimizer schedule")
        if keywords:
            decomposed.append(" ".join(keywords[:6]))
        return _unique(item[:240].strip() for item in decomposed if item.strip())[: self.max_queries_per_hop]

    def _ingest_results(
        self,
        hop: int,
        search_results: Sequence[SearchResult],
        evidence_by_id: Dict[str, Evidence],
    ) -> None:
        for result in search_results:
            for paper in result.papers:
                paper_id = str(paper["arxiv_id"])
                existing = evidence_by_id.get(paper_id)
                candidate = Evidence(
                    arxiv_id=paper_id,
                    title=str(paper.get("title", paper_id)),
                    score=float(paper.get("score", 0.0)),
                    source_query=result.query,
                    hop=hop,
                    published=str(paper.get("published", "")),
                    url=str(paper.get("url", "")),
                    abstract=str(paper.get("abstract", "")),
                    metadata={"backend": result.backend, "collection": result.collection},
                )
                if existing is None or candidate.score > existing.score:
                    evidence_by_id[paper_id] = candidate

    def _generate_follow_up_queries(
        self,
        question: str,
        coverage: CoverageReport,
        evidences: Sequence[Evidence],
    ) -> List[str]:
        if self.query_planner is not None:
            context = {
                "question": question,
                "coverage_report": coverage.to_dict(),
                "papers": [self._evidence_to_paper(item) for item in evidences[:8]],
            }
            planned = self.query_planner(question, context, self.planner_model)
            if planned:
                return _unique(planned)[: self.max_queries_per_hop]
        return _unique(coverage.recommended_next_queries)[: self.max_queries_per_hop]

    def _derive_insights(
        self,
        question: str,
        evidences: Sequence[Evidence],
        technique_families: Sequence[str],
        coverage: CoverageReport,
    ) -> List[str]:
        insights: List[str] = []
        if evidences:
            insights.append(f"Retrieved {len(evidences)} unique papers for '{question}'.")
            insights.append(f"Highest-scoring paper: {evidences[0].title}.")
        if technique_families:
            insights.append("Observed technique families: " + ", ".join(technique_families) + ".")
        if coverage.missing_dimensions:
            insights.append("Remaining weak coverage: " + ", ".join(coverage.missing_dimensions) + ".")
        return insights[:4]

    @staticmethod
    def _evidence_to_paper(evidence: Evidence) -> Dict[str, Any]:
        return {
            "arxiv_id": evidence.arxiv_id,
            "title": evidence.title,
            "score": evidence.score,
            "published": evidence.published,
            "url": evidence.url,
            "abstract": evidence.abstract,
            "source_query": evidence.source_query,
            "hop": evidence.hop,
        }


def _keyword_candidates(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower())
    filtered = [token for token in tokens if token not in STOPWORDS and len(token) > 2]
    return _unique(filtered)


def _unique(items: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output
