from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

from .types import CoverageReport, Evidence


COVERAGE_DIMENSIONS = {
    "architecture": ("architecture", "network", "transformer", "rnn", "mamba", "attention"),
    "optimization": ("optimizer", "adam", "warmup", "schedule", "training", "muon", "soap"),
    "compression_quantization": ("quant", "binary", "ternary", "fp8", "compression", "low precision"),
    "parameter_sharing": ("weight tying", "parameter sharing", "shared", "tied", "recurrent"),
    "evaluation_benchmark_fit": ("benchmark", "evaluation", "leaderboard", "ablation", "bpb"),
    "failure_modes": ("failure", "limitation", "instability", "collapse", "degradation"),
    "novelty_overlap": ("prior work", "baseline", "comparison", "related work", "survey"),
}

TECHNIQUE_PATTERNS = {
    "quantization": ("quant", "binary", "ternary", "fp8", "low precision", "bitnet"),
    "parameter_sharing": ("weight sharing", "parameter sharing", "shared", "tied", "recurrent"),
    "distillation": ("distill", "teacher", "student"),
    "optimization": ("optimizer", "adam", "muon", "warmup", "schedule", "training"),
    "attention": ("attention", "gqa", "mqa", "linear attention"),
    "compression": ("compression", "compact", "tiny", "small", "efficient"),
    "evaluation": ("benchmark", "evaluation", "ablation", "leaderboard"),
}

FAILURE_MODE_HINTS = {
    "quantization": "Quantized training may destabilize early optimization or erase gains under a short budget.",
    "parameter_sharing": "Parameter sharing can reduce capacity faster than checkpoint size.",
    "distillation": "Distillation may violate the compute budget if the teacher path is not amortized.",
    "optimization": "Training gains may depend on fragile schedules and may not reproduce in short runs.",
    "attention": "Attention simplifications can regress quality when routing or sequence assumptions break.",
    "compression": "Apparent compression wins may disappear once launch overhead and runtime costs are counted.",
}


class ReflectionEngine:
    def summarize_evidence(self, question: str, evidences: Sequence[Evidence]) -> CoverageReport:
        return build_coverage_report(question=question, evidences=evidences)

    def detect_technique_families(self, evidences: Iterable[Evidence]) -> List[str]:
        families: List[str] = []
        for evidence in evidences:
            text = _paper_text(evidence)
            for label, patterns in TECHNIQUE_PATTERNS.items():
                if label in families:
                    continue
                if any(pattern in text for pattern in patterns):
                    families.append(label)
        return families

    def derive_failure_modes(self, technique_families: Sequence[str], coverage: CoverageReport) -> List[str]:
        risks = [FAILURE_MODE_HINTS[label] for label in technique_families if label in FAILURE_MODE_HINTS]
        risks.extend(coverage.gaps)
        return _unique(risks) or [
            "Literature coverage is still shallow; false novelty and missed baselines remain the main risks."
        ]


def build_coverage_report(question: str, evidences: Sequence[Evidence]) -> CoverageReport:
    question = question.strip()
    papers_by_id: Dict[str, List[Evidence]] = defaultdict(list)
    for evidence in evidences:
        papers_by_id[evidence.arxiv_id].append(evidence)

    dimension_scores: Dict[str, float] = {}
    supported_dimensions: List[str] = []
    missing_dimensions: List[str] = []
    contradictions = _detect_contradictions(papers_by_id)
    novelty_risks = _novelty_risks(question, evidences)

    all_text = " ".join([question] + [_paper_text(item) for item in evidences]).lower()
    for dimension, patterns in COVERAGE_DIMENSIONS.items():
        hits = sum(1 for pattern in patterns if pattern in all_text)
        score = min(1.0, hits / max(1, min(len(patterns), 3)))
        dimension_scores[dimension] = round(score, 3)
        if score >= 0.34:
            supported_dimensions.append(dimension)
        else:
            missing_dimensions.append(dimension)

    gaps = [
        _gap_message(dimension)
        for dimension in missing_dimensions
    ]
    recommended_next_queries = _recommended_queries(question, missing_dimensions, evidences)
    coverage_score = round(sum(dimension_scores.values()) / max(1, len(dimension_scores)), 3)

    return CoverageReport(
        question=question,
        coverage_score=coverage_score,
        dimension_scores=dimension_scores,
        supported_dimensions=supported_dimensions,
        missing_dimensions=missing_dimensions,
        gaps=_unique(gaps),
        contradictions=contradictions,
        novelty_risks=novelty_risks,
        recommended_next_queries=recommended_next_queries,
    )


def _recommended_queries(question: str, missing_dimensions: Sequence[str], evidences: Sequence[Evidence]) -> List[str]:
    query_terms = _unique(
        token
        for evidence in evidences
        for token in re.findall(r"[a-z0-9][a-z0-9\-]+", evidence.title.lower())
        if len(token) > 4
    )[:4]
    suggestions: List[str] = []
    for dimension in missing_dimensions:
        if dimension == "evaluation_benchmark_fit":
            suggestions.append(f"{question} benchmark ablation leaderboard")
        elif dimension == "compression_quantization":
            suggestions.append(f"{question} quantization compression low precision")
        elif dimension == "parameter_sharing":
            suggestions.append(f"{question} parameter sharing tied weights")
        elif dimension == "optimization":
            suggestions.append(f"{question} optimizer warmup schedule")
        elif dimension == "failure_modes":
            suggestions.append(f"{question} failure modes limitations instability")
        elif dimension == "novelty_overlap":
            suggestions.append(f"{question} prior work baseline comparison")
        else:
            suggestions.append(f"{question} {dimension.replace('_', ' ')}")
    if query_terms:
        suggestions.append(f"{question} {' '.join(query_terms)}")
    return _unique(suggestions)[:5]


def _novelty_risks(question: str, evidences: Sequence[Evidence]) -> List[str]:
    title_tokens = [set(re.findall(r"[a-z0-9]+", evidence.title.lower())) for evidence in evidences]
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    overlapping = []
    for evidence, tokens in zip(evidences, title_tokens):
        overlap = len(question_tokens & tokens) / max(1, len(question_tokens | tokens))
        if overlap >= 0.3:
            overlapping.append(
                f"{evidence.title} has high lexical overlap with the proposed idea and may reduce novelty."
            )
    return overlapping[:5]


def _detect_contradictions(papers_by_id: Dict[str, List[Evidence]]) -> List[str]:
    contradictions: List[str] = []
    contradictory_terms = {"failure", "limitation", "negative", "unstable"}
    positive_terms = {"improved", "effective", "efficient", "scaling"}
    for paper_id, items in papers_by_id.items():
        text = " ".join(_paper_text(item) for item in items)
        lowered = text.lower()
        if any(term in lowered for term in contradictory_terms) and any(term in lowered for term in positive_terms):
            contradictions.append(f"Mixed evidence around {paper_id}: titles suggest both gains and limitations.")
    return contradictions


def _paper_text(evidence: Evidence) -> str:
    return " ".join(
        [
            evidence.title,
            evidence.abstract or "",
            " ".join(evidence.technique_families),
            " ".join(evidence.notes),
        ]
    ).lower()


def _gap_message(dimension: str) -> str:
    return f"Coverage is weak for {dimension.replace('_', ' ')}."


def _unique(items: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output
