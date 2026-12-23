import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence


DEFAULT_SSH_COMMAND: Sequence[str] = (
    "ssh",
    "-i",
    os.getenv("ARXIV_SSH_KEY", os.path.expanduser("~/.ssh/id_ed25519")),
    "-p",
    "40000",
    os.getenv("ARXIV_SSH_HOST", "user@example-host"),
    "python3",
    os.getenv("ARXIV_SEARCH_CLI", "search_cli.py"),
)
DEFAULT_COLLECTION = "arxiv_robotics"
DEFAULT_LIMIT = 15


@dataclass(frozen=True)
class SearchPaper:
    rank: int
    arxiv_id: str
    published: str
    score: float
    title: str
    url: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "arxiv_id": self.arxiv_id,
            "published": self.published,
            "score": self.score,
            "title": self.title,
            "url": self.url,
        }


class ArxivGPTClient:
    def __init__(
        self,
        ssh_command: Sequence[str] | None = None,
        collection: str = DEFAULT_COLLECTION,
        timeout_seconds: int = 120,
    ) -> None:
        if ssh_command is None:
            # Implicit remote SSH transport is disabled by default; configure an explicit
            # backend (e.g. Qdrant or MyBase HTTP) or pass ssh_command explicitly.
            
            raise RuntimeError(
                "implicit SSH retrieval is disabled; pass ssh_command explicitly or "
                "use live MyBase (retrieval.create_backend('mybase'))")
        self.ssh_command = list(ssh_command)
        self.collection = collection
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, top_k: int = DEFAULT_LIMIT) -> Dict[str, Any]:
        query = query.strip()
        if not query:
            raise ValueError("query must be non-empty")

        # Sanitize query for SSH safety
        import re as _re
        clean_q = _re.sub(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}[_A-Za-z0-9]*", "", query)
        clean_q = _re.sub(r"BPB [0-9.]+:?", "", clean_q)
        clean_q = _re.sub(r"arXiv:[0-9.]+", "", clean_q)
        clean_q = _re.sub(r"[^a-zA-Z0-9 +/-]", " ", clean_q)
        clean_q = " ".join(clean_q.split())[:120].strip() or "tiny language model"
        # Build remote command — use --json for structured output with abstracts
        remote_cmd = f"python3 search_cli.py {shlex.quote(clean_q)} --no-synthesis --json -n {top_k} -c {shlex.quote(self.collection)}"
        # SSH base command without search_cli.py part
        ssh_base = self.ssh_command[:self.ssh_command.index("python3")] if "python3" in self.ssh_command else self.ssh_command[:6]
        command = [*ssh_base, remote_cmd]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=True,
        )
        # Try JSON parse first (new --json mode), fall back to text parsing
        stdout = result.stdout.strip()
        try:
            data = json.loads(stdout)
            return self._parse_json_output(query=query, data=data)
        except (json.JSONDecodeError, ValueError):
            return self._parse_search_output(query=query, raw_output=result.stdout)

    def novelty_check(self, idea: str | Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        idea_text = _idea_to_text(idea)
        queries = _build_novelty_queries(idea)
        query_results = [self.search(query, top_k=top_k) for query in queries]
        ranked_papers = _dedupe_papers(query_results)
        overlap_scores = [
            _paper_overlap_score(idea_text=idea_text, title=paper["title"])
            for paper in ranked_papers
        ]
        max_overlap = max(overlap_scores, default=0.0)
        reusable_techniques = _extract_techniques(ranked_papers)
        return {
            "idea_text": idea_text,
            "overlap_score": round(max_overlap, 3),
            "is_likely_novel": max_overlap < 0.55,
            "closest_prior_papers": ranked_papers[:top_k],
            "reusable_techniques": reusable_techniques,
            "likely_failure_modes": _infer_failure_modes(idea_text, reusable_techniques),
            "query_trace": [
                {
                    "query": result["query"],
                    "result_count": len(result["papers"]),
                    "top_paper_ids": [paper["arxiv_id"] for paper in result["papers"][:3]],
                }
                for result in query_results
            ],
        }

    def technique_mining(self, topic: str, top_k: int = 5) -> Dict[str, Any]:
        topic = topic.strip()
        if not topic:
            raise ValueError("topic must be non-empty")
        queries = [
            f"{topic} tiny language models",
            f"{topic} parameter sharing compression",
            f"{topic} efficient training quantization",
        ]
        query_results = [self.search(query, top_k=top_k) for query in queries]
        ranked_papers = _dedupe_papers(query_results)
        return {
            "topic": topic,
            "papers": ranked_papers,
            "technique_families": _extract_techniques(ranked_papers),
            "query_trace": [result["query"] for result in query_results],
        }

    @staticmethod
    def _parse_json_output(query: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse JSON output from search_cli.py --json (includes abstracts)."""
        papers = []
        for i, p in enumerate(data.get("papers", []), 1):
            papers.append(SearchPaper(
                rank=i,
                arxiv_id=str(p.get("paper_id", f"unknown-{i}")),
                published=str(p.get("published", ""))[:10],
                score=float(p.get("score", 0.0)),
                title=str(p.get("title", "")),
                url=f"https://arxiv.org/abs/{p.get('paper_id', '')}",
            ).to_dict())
            # Attach abstract to the paper dict
            abstract = p.get("abstract", "")
            if abstract:
                papers[-1]["abstract"] = abstract[:1000]
            category = p.get("primary_category", "")
            if category:
                papers[-1]["category"] = category
        return {
            "query": query,
            "collection": data.get("collection", DEFAULT_COLLECTION),
            "reported_count": len(papers),
            "papers": papers,
            "raw_output": json.dumps(data),
        }

    @staticmethod
    def _parse_search_output(query: str, raw_output: str) -> Dict[str, Any]:
        collection_match = re.search(r"📚 Collection:\s+([^\n]+)", raw_output)
        count_match = re.search(r"✅ Found\s+(\d+)\s+papers", raw_output)
        papers: List[SearchPaper] = []
        paper_pattern = re.compile(
            r"(?m)^(\d+)\.\s+\[([^\]]+)\]\s+\(([^)]+)\)\s+score=([0-9.]+)\n"
            r"\s+([^\n]+)\n"
            r"\s+(https?://[^\s]+)"
        )
        for match in paper_pattern.finditer(raw_output):
            papers.append(
                SearchPaper(
                    rank=int(match.group(1)),
                    arxiv_id=match.group(2),
                    published=match.group(3),
                    score=float(match.group(4)),
                    title=match.group(5).strip(),
                    url=match.group(6).strip(),
                )
            )
        return {
            "query": query,
            "collection": collection_match.group(1).strip() if collection_match else DEFAULT_COLLECTION,
            "reported_count": int(count_match.group(1)) if count_match else len(papers),
            "papers": [paper.to_dict() for paper in papers],
            "raw_output": raw_output,
            "command_preview": " ".join(shlex.quote(part) for part in DEFAULT_SSH_COMMAND),
        }


def arxiv_search(query: str, top_k: int = DEFAULT_LIMIT) -> Dict[str, Any]:
    return ArxivGPTClient().search(query=query, top_k=top_k)


def novelty_check(idea: str | Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
    return ArxivGPTClient().novelty_check(idea=idea, top_k=top_k)


def find_techniques(name: str, top_k: int = 5) -> Dict[str, Any]:
    return ArxivGPTClient().technique_mining(topic=name, top_k=top_k)


def _idea_to_text(idea: str | Dict[str, Any]) -> str:
    if isinstance(idea, str):
        return idea.strip()
    parts = [
        str(idea.get("Name", "")).strip(),
        str(idea.get("Title", "")).strip(),
        str(idea.get("Experiment", "")).strip(),
    ]
    extra = idea.get("Description")
    if extra:
        parts.append(str(extra).strip())
    return " ".join(part for part in parts if part)


def _build_novelty_queries(idea: str | Dict[str, Any]) -> List[str]:
    if isinstance(idea, str):
        base = idea.strip()
        return [base, f"{base} language model compression", f"{base} quantization training"]

    name = str(idea.get("Name", "")).replace("_", " ").strip()
    title = str(idea.get("Title", "")).strip()
    experiment = str(idea.get("Experiment", "")).strip()
    queries = [query for query in (title, name, experiment) if query]
    if not queries:
        raise ValueError("idea must contain text content")
    first = queries[0]
    queries.extend(
        [
            f"{first} tiny language models",
            f"{first} parameter sharing quantization",
        ]
    )
    return _unique_preserve_order(query[:240] for query in queries)


def _dedupe_papers(results: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for result in results:
        for paper in result["papers"]:
            existing = merged.get(paper["arxiv_id"])
            if existing is None or paper["score"] > existing["score"]:
                merged[paper["arxiv_id"]] = paper
    return sorted(merged.values(), key=lambda paper: (-paper["score"], paper["rank"]))


def _extract_techniques(papers: Iterable[Dict[str, Any]]) -> List[str]:
    technique_keywords = {
        "quantization": {"quantization", "ternary", "binary", "bitnet", "low precision"},
        "parameter_sharing": {"sharing", "weight tying", "tied", "shareable", "shared"},
        "distillation": {"distillation", "distilled", "teacher"},
        "optimizer": {"optimizer", "adam", "muon", "shampoo", "soap", "momentum"},
        "tokenization": {"byte", "bpe", "tokenizer", "tokenization", "embedding"},
        "attention": {"attention", "mamba", "linear attention", "grouped-query"},
        "compression": {"compression", "compact", "tiny", "small", "efficient"},
    }
    found: List[str] = []
    for paper in papers:
        title = paper["title"].lower()
        for label, keywords in technique_keywords.items():
            if label in found:
                continue
            if any(keyword in title for keyword in keywords):
                found.append(label)
    return found


def _infer_failure_modes(idea_text: str, techniques: Sequence[str]) -> List[str]:
    lowered = idea_text.lower()
    failures: List[str] = []
    if "quant" in lowered or "ternary" in lowered or "binary" in lowered:
        failures.append("Quantized training may destabilize early optimization under the 10-minute budget.")
    if "share" in lowered or "tied" in lowered:
        failures.append("Aggressive parameter sharing can reduce capacity faster than it reduces checkpoint size.")
    if "distill" in lowered:
        failures.append("Distillation may be compute-negative if the teacher pipeline adds latency on the target GPU.")
    if "moe" in lowered or "expert" in lowered:
        failures.append("Sparse routing overhead can erase gains for very small models.")
    if "token" in lowered or "byte" in lowered:
        failures.append("Byte-level or reduced-vocabulary variants can regress BPB if sequence length grows too much.")
    if not failures and techniques:
        failures.append("The literature overlaps with established techniques, so execution risk is mainly integration quality.")
    return failures


def _paper_overlap_score(idea_text: str, title: str) -> float:
    idea_tokens = set(_normalize_tokens(idea_text))
    title_tokens = set(_normalize_tokens(title))
    if not idea_tokens or not title_tokens:
        return 0.0
    return len(idea_tokens & title_tokens) / len(idea_tokens | title_tokens)


def _normalize_tokens(text: str) -> List[str]:
    return [token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2]


def _unique_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ArxivGPT searches over SSH.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=DEFAULT_LIMIT)

    novelty_parser = subparsers.add_parser("novelty")
    novelty_parser.add_argument("idea")
    novelty_parser.add_argument("--top-k", type=int, default=5)

    techniques_parser = subparsers.add_parser("techniques")
    techniques_parser.add_argument("topic")
    techniques_parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    if args.command == "search":
        print(json.dumps(arxiv_search(args.query, top_k=args.top_k), indent=2))
    elif args.command == "novelty":
        print(json.dumps(novelty_check(args.idea, top_k=args.top_k), indent=2))
    else:
        print(json.dumps(find_techniques(args.topic, top_k=args.top_k), indent=2))
