import json
import os.path as osp
from copy import deepcopy
from typing import Any, Dict, List

from retrieval import MultiHopSearcher, create_backend


class ArxivIdeaGenerator:
    def __init__(self, searcher: MultiHopSearcher | None = None, backend=None) -> None:
        self.searcher = searcher or MultiHopSearcher(backend=backend or create_backend("mybase"))

    def literature_review(
        self,
        idea: Dict[str, Any],
        top_k: int = 5,
        max_hops: int = 3,
    ) -> Dict[str, Any]:
        title = str(idea.get("Title", idea.get("Name", ""))).strip()
        experiment = str(idea.get("Experiment", "")).strip()
        base_query = title or experiment
        if not base_query:
            raise ValueError("idea must include at least a Title, Name, or Experiment field")

        if self.searcher.top_k_per_query != top_k or self.searcher.max_hops != max_hops:
            searcher = MultiHopSearcher(
                backend=self.searcher.backend,
                top_k_per_query=top_k,
                max_hops=max_hops,
            )
        else:
            searcher = self.searcher
        literature_map = searcher.search(base_query)
        return {
            "queries": literature_map.recommended_next_queries or [hop_query for hop in literature_map.hops for hop_query in hop.queries],
            "papers": literature_map.papers[: max(top_k, 5)],
            "technique_families": literature_map.technique_families,
            "failure_modes": literature_map.failure_modes,
            "coverage_summary": literature_map.coverage_summary,
            "novelty_risks": literature_map.novelty_risks,
            "literature_map": literature_map.to_dict(),
        }

    def enrich_idea(self, idea: Dict[str, Any], top_k: int = 5, max_hops: int = 3) -> Dict[str, Any]:
        enriched = deepcopy(idea)
        enriched["literature_review"] = self.literature_review(enriched, top_k=top_k, max_hops=max_hops)
        enriched["literature_map"] = enriched["literature_review"]["literature_map"]
        enriched["novelty_check"] = {
            "is_likely_novel": not enriched["literature_review"]["novelty_risks"],
            "closest_prior_papers": enriched["literature_review"]["papers"][:top_k],
            "likely_failure_modes": enriched["literature_review"]["failure_modes"],
            "query_trace": [
                {
                    "hop": hop["hop"],
                    "queries": hop["queries"],
                    "new_paper_ids": hop["new_paper_ids"],
                }
                for hop in enriched["literature_map"]["hops"]
            ],
            "overlap_risks": enriched["literature_review"]["novelty_risks"],
        }
        enriched["novel"] = enriched["novelty_check"]["is_likely_novel"]
        enriched["related_work"] = enriched["novelty_check"]["closest_prior_papers"]
        enriched["technique_families"] = enriched["literature_review"]["technique_families"]
        enriched["supporting_clusters"] = enriched["literature_review"]["technique_families"]
        enriched["adversarial_concerns"] = enriched["literature_review"]["failure_modes"]
        enriched["recommended_ablations"] = enriched["literature_map"]["recommended_next_queries"]
        return enriched

    def generate_from_seed_ideas(
        self,
        base_dir: str,
        output_filename: str = "ideas.json",
        top_k: int = 5,
        max_hops: int = 3,
    ) -> List[Dict[str, Any]]:
        with open(osp.join(base_dir, "seed_ideas.json"), "r") as handle:
            seed_ideas = json.load(handle)
        enriched_ideas = [self.enrich_idea(idea, top_k=top_k, max_hops=max_hops) for idea in seed_ideas]
        with open(osp.join(base_dir, output_filename), "w") as handle:
            json.dump(enriched_ideas, handle, indent=2)
        return enriched_ideas


def generate_ideas_with_literature(
    base_dir: str,
    output_filename: str = "ideas.json",
    top_k: int = 5,
    max_hops: int = 3,
    backend=None,
) -> List[Dict[str, Any]]:
    generator = ArxivIdeaGenerator(backend=backend)
    return generator.generate_from_seed_ideas(
        base_dir=base_dir,
        output_filename=output_filename,
        top_k=top_k,
        max_hops=max_hops,
    )
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Enrich AI-Scientist seed ideas with multi-hop literature retrieval.")
    parser.add_argument("--base-dir", required=True, help="Directory containing seed_ideas.json")
    parser.add_argument("--output-filename", default="ideas.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-hops", type=int, default=3)
    parser.add_argument("--backend", default="mybase", choices=("mybase", "qdrant", "arxivgpt", "pico", "combined", "hipporag"))
    parser.add_argument("--url", default="", help="Optional URL for the selected HTTP/MyBase backend.")
    args = parser.parse_args()

    backend_kwargs = {}
    if args.url:
        if args.backend not in {"mybase", "pico"}:
            parser.error("--url is only supported for the mybase or pico backend")
        backend_kwargs["url"] = args.url
    ideas = generate_ideas_with_literature(
        base_dir=args.base_dir,
        output_filename=args.output_filename,
        top_k=args.top_k,
        max_hops=args.max_hops,
        backend=create_backend(args.backend, **backend_kwargs),
    )
    print(json.dumps(ideas, indent=2))
