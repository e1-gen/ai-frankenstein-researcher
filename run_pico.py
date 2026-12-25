#!/usr/bin/env python3
"""
Run Frankenstein pipeline with PICO finance profile.

Uses a finance papers corpus via Qdrant or HTTP retrieval API instead of arXiv.
Generates trading strategy hypotheses instead of ML model improvements.
"""
import argparse
import json
import os
import sys
import time
import traceback

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from profiles.pico import (
    SEED_TOPICS, IDEA_SYSTEM_PROMPT, CRITIQUE_SYSTEM_PROMPT,
    SYNTHESIS_PROMPT_TEMPLATE,
)
from memory.self_learn import (
    extract_skills, load_skills, get_proven_queries, get_knowledge_summary,
    update_knowledge_from_record, consolidate,
)

# Output
MEMORY_DIR = Path("research_memory/pico")
OUTPUT_FILE = ""
LOG_FILE = "/tmp/pico_frankenstein.log"

# LLM config
GROK_KEY = os.environ.get("GROK_API_KEY", "")
LLM_URL = "https://api.x.ai/v1/chat/completions"
LLM_MODEL = "grok-4-1-fast-reasoning"


def _ensure_output_file():
    global OUTPUT_FILE
    if not OUTPUT_FILE:
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE = str(MEMORY_DIR / f"pico_run_{time.strftime('%Y%m%d_%H%M')}.jsonl")
    return OUTPUT_FILE


def _get_grok_key():
    key = os.environ.get("GROK_API_KEY") or GROK_KEY
    if not key:
        raise RuntimeError("GROK_API_KEY is required for LLM calls")
    return key

_token_usage = {"input": 0, "output": 0, "calls": 0}


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def llm_call(messages, max_tokens=4000, temperature=0.15):
    import requests
    api_key = _get_grok_key()
    for attempt in range(3):
        try:
            resp = requests.post(LLM_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": LLM_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
                timeout=120)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            _token_usage["input"] += usage.get("prompt_tokens", 0)
            _token_usage["output"] += usage.get("completion_tokens", 0)
            _token_usage["calls"] += 1
            result = (data["choices"][0]["message"]["content"] or "").strip()
            if result:
                return result
            time.sleep(3)
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(3)
    return ""


def search_finance_rag(query, limit=10):
    """Search the reusable PICO tool, preserving hydrated evidence and provenance."""
    from retrieval.backends import PicoBackend
    return PicoBackend().search(query, limit).papers


def multi_hop_search(topic, max_hops=2, papers_per_query=8):
    """Multi-hop search: decompose → search → reflect → follow-up."""
    all_papers = []
    seen_titles = set()
    queries = [topic, f"{topic} empirical results", f"{topic} failure modes risks"]

    for hop in range(max_hops):
        for q in queries[:5]:
            try:
                papers = search_finance_rag(q, limit=papers_per_query)
                for p in papers:
                    title = p["title"]
                    if title not in seen_titles:
                        seen_titles.add(title)
                        all_papers.append(p)
            except Exception as e:
                log(f"    Search error ({q[:40]}): {e}")
            time.sleep(0.3)

        if hop == 0 and all_papers:
            # Generate follow-up queries from first hop results
            titles = "\n".join(f"- {p['title']}" for p in all_papers[:10])
            follow_up = llm_call([
                {"role": "system", "content": "Generate 3 follow-up search queries to deepen this research. Return one query per line, nothing else."},
                {"role": "user", "content": f"Topic: {topic}\nPapers found:\n{titles}"}
            ], max_tokens=200)
            queries = [q.strip("- ").strip() for q in follow_up.split("\n") if q.strip()][:3]
            log(f"    Hop {hop+1}: {len(all_papers)} papers, follow-ups: {queries}")

    return all_papers


def generate_hypothesis(topic, papers):
    """Generate trading hypothesis from papers."""
    papers_text = "\n".join(
        f"- {p['title']}" + (f"\n  Abstract: {p['abstract'][:300]}" if p.get('abstract') else "")
        for p in papers[:15]
    )

    knowledge = get_knowledge_summary()
    knowledge_section = f"\nPRIOR KNOWLEDGE:\n{knowledge}\n" if knowledge else ""

    prompt = f"""{IDEA_SYSTEM_PROMPT}
{knowledge_section}
TOPIC: {topic}

RELEVANT PAPERS ({len(papers)} found):
{papers_text}

Generate a HYPOTHESIS CARD as JSON:
{{
  "topic": "short name",
  "thesis": "specific testable claim about market edge",
  "mechanism": "WHY does this edge exist?",
  "edge_estimate": "expected return per trade after costs",
  "capital_needed": "minimum EUR",
  "data_sources": ["free APIs/websites needed"],
  "implementation_complexity": "trivial/easy/medium/hard",
  "time_to_mvp": "hours/days to build minimal test",
  "risks": ["top 3 risks"],
  "test_plan": "first concrete action to validate",
  "confidence": "low/medium/high",
  "supporting_papers": ["top 3 paper titles"]
}}"""

    result = llm_call([{"role": "user", "content": prompt}], max_tokens=2000)
    return result


def research_data_requirements(hypothesis_text, papers):
    """Data Intelligence Layer: for each hypothesis, research what data sources
    are needed to actually execute and monitor the strategy.

    This is the critical layer — a strategy without data is dead.
    The system must think like a trader: what do I need to watch, where do I get it,
    how fresh must it be, and what's the cost.
    """
    papers_context = "\n".join(
        f"- {p['title']}" + (f" ({p.get('source', '')})" if p.get('source') else "")
        for p in papers[:10]
    )

    prompt = f"""You are a quantitative trading infrastructure architect.
Given a trading hypothesis, your job is to produce a COMPLETE data requirements specification.
Think like someone who needs to BUILD this strategy from scratch with zero existing data.

HYPOTHESIS:
{hypothesis_text}

SUPPORTING PAPERS:
{papers_context}

For this strategy to work in practice, specify ALL data sources needed.
Return JSON:
{{
  "critical_data": [
    {{
      "what": "exactly what data is needed (be specific: OHLCV 1min candles, order book L2, etc)",
      "why": "how this data is used in the strategy decision",
      "sources": [
        {{
          "name": "specific API/website/service name",
          "url": "actual URL or endpoint",
          "access": "free/freemium/paid/official API / open dataset",
          "cost": "free / $X per month / rate limits",
          "latency": "real-time / 15min delay / daily / weekly",
          "format": "REST JSON / WebSocket / CSV download / official API / open dataset",
          "auth": "API key / OAuth / none",
          "python_lib": "ccxt / requests / specific SDK name"
        }}
      ],
      "min_history": "how much historical data needed for backtest",
      "update_frequency": "how often must this data refresh during live trading"
    }}
  ],
  "market_signals": [
    {{
      "signal": "specific signal name (e.g. funding rate, open interest delta, sentiment score)",
      "source": "where to get it",
      "how_to_compute": "raw data → signal transformation",
      "importance": "critical/useful/nice-to-have"
    }}
  ],
  "news_and_events": [
    {{
      "type": "what kind of news/events matter (earnings, regulatory, social media, etc)",
      "source": "specific feed/API",
      "access": "free/paid",
      "latency_requirement": "must be within X minutes/hours of event"
    }}
  ],
  "monitoring_dashboard": {{
    "metrics_to_track": ["list of KPIs for live monitoring"],
    "alerting_conditions": ["when to alert the trader"],
    "data_freshness_requirement": "maximum acceptable data delay"
  }},
  "total_monthly_cost": "estimated total cost for all data sources",
  "feasibility": "fully_free / mostly_free / needs_paid_data / expensive",
  "bottleneck": "the single hardest data source to obtain"
}}

Be EXHAUSTIVE. Include alternative sources for each data need.
For crypto: prefer ccxt-compatible exchanges.
For prediction markets: check Polymarket, Kalshi, Metaculus APIs.
For sentiment: check Reddit API, Twitter/X API, Google Trends, Fear&Greed Index.
For news: check NewsAPI, CryptoPanic, RSS feeds.
For academic: FRED, World Bank, OECD (economic indicators).
Always include the ACTUAL URL where possible."""

    return llm_call([{"role": "user", "content": prompt}], max_tokens=4000, temperature=0.1)


def research_data_sources_rag(hypothesis_text):
    """Search finance RAG specifically for data source methodology papers."""
    data_queries = [
        "alternative data sources trading strategy empirical",
        "market microstructure data requirements algorithmic trading",
        "sentiment analysis data pipeline financial markets",
        "high frequency data sources retail traders accessible",
    ]
    # Extract key terms from hypothesis for targeted search
    hyp_lower = hypothesis_text.lower()
    if "prediction market" in hyp_lower:
        data_queries.append("prediction market data API historical resolution")
    if "crypto" in hyp_lower or "bitcoin" in hyp_lower:
        data_queries.append("cryptocurrency exchange data aggregation order book")
    if "sentiment" in hyp_lower:
        data_queries.append("social media sentiment financial prediction NLP pipeline")
    if "momentum" in hyp_lower:
        data_queries.append("momentum strategy data requirements lookback period optimization")
    if "arbitrage" in hyp_lower:
        data_queries.append("cross-exchange arbitrage latency data infrastructure")

    all_papers = []
    seen = set()
    for q in data_queries[:6]:
        try:
            papers = search_finance_rag(q, limit=5)
            for p in papers:
                if p["title"] not in seen:
                    seen.add(p["title"])
                    all_papers.append(p)
        except:
            pass
        time.sleep(0.3)
    return all_papers


def critique_hypothesis(hypothesis_text, data_requirements=""):
    """Adversarial critique of a trading hypothesis, including data feasibility."""
    data_section = ""
    if data_requirements:
        data_section = f"""

DATA REQUIREMENTS ANALYSIS:
{data_requirements[:2000]}

Also evaluate: are the data requirements realistic? Can a solo developer
actually get all this data? What's missing?"""

    prompt = f"""{CRITIQUE_SYSTEM_PROMPT}

HYPOTHESIS:
{hypothesis_text}
{data_section}

Write a structured critique (3-5 paragraphs). Include a section on DATA FEASIBILITY.
End with VERDICT: PASS / FAIL / NEEDS_WORK."""

    return llm_call([{"role": "user", "content": prompt}], max_tokens=2000)


def run_topic(topic, idx, total):
    """Run full pipeline for one topic."""
    log(f"[{idx}/{total}] TOPIC: {topic[:60]}")

    # Step 1: Multi-hop search
    log(f"  Step 1: Searching finance RAG...")
    papers = multi_hop_search(topic)
    log(f"  Found {len(papers)} papers")

    if not papers:
        log(f"  SKIP: no papers found")
        return None

    # Step 2: Generate hypothesis
    log(f"  Step 2: Generating hypothesis...")
    hypothesis = generate_hypothesis(topic, papers)
    log(f"  Hypothesis: {len(hypothesis)} chars")

    # Step 3: Data Intelligence — what data does this strategy need?
    log(f"  Step 3: Researching data requirements...")
    data_papers = research_data_sources_rag(hypothesis)
    log(f"    Found {len(data_papers)} data methodology papers")
    data_requirements = research_data_requirements(hypothesis, papers + data_papers)
    log(f"  Data spec: {len(data_requirements)} chars")

    # Step 4: Critique (now includes data feasibility)
    log(f"  Step 4: Critiquing (with data feasibility)...")
    critique = critique_hypothesis(hypothesis, data_requirements)
    verdict = "UNKNOWN"
    if "VERDICT:" in critique:
        verdict = critique.split("VERDICT:")[-1].strip().split()[0]
    log(f"  Verdict: {verdict}")

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "topic": topic,
        "papers_found": len(papers),
        "data_papers_found": len(data_papers),
        "papers": [{"title": p["title"], "abstract": p.get("abstract", "")[:200]} for p in papers[:10]],
        "hypothesis": hypothesis,
        "data_requirements": data_requirements,
        "critique": critique,
        "verdict": verdict,
    }

    # Save
    with open(_ensure_output_file(), "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Self-learning
    try:
        extract_skills(record)
        update_knowledge_from_record(record)
    except Exception as e:
        log(f"  Self-learn: {e}")

    return record


def run_synthesis(results):
    """Cross-hypothesis synthesis — find best strategy combinations."""
    log("=" * 60)
    log("SYNTHESIS: Cross-hypothesis analysis")

    ideas_text = "\n".join(
        f"#{i+1} [{r['topic'][:30]}] verdict={r['verdict']}: {r['hypothesis'][:200]}"
        for i, r in enumerate(results) if r
    )

    # RAG evidence for combinations
    combo_queries = [
        "combining momentum and mean reversion strategies portfolio",
        "prediction market arbitrage cross-platform opportunities",
        "Kelly criterion optimal position sizing micro capital",
        "machine learning trading strategy small capital empirical",
    ]
    evidence_parts = []
    for q in combo_queries:
        try:
            hits = search_finance_rag(q, limit=3)
            evidence_parts.append(f"'{q}': {[h['title'][:60] for h in hits]}")
        except:
            pass

    evidence_text = "\n".join(evidence_parts)
    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
        n_ideas=len(results), ideas_text=ideas_text[:8000], evidence_text=evidence_text
    )

    synthesis = llm_call([
        {"role": "system", "content": "Return strict JSON. Be honest about proven vs speculative."},
        {"role": "user", "content": prompt}
    ], max_tokens=4000)

    synthesis_file = _ensure_output_file().replace(".jsonl", "_synthesis.json")
    with open(synthesis_file, "w") as f:
        f.write(synthesis)
    log(f"Synthesis saved: {synthesis_file}")
    return synthesis


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run the Frankenstein PICO quantitative-finance research profile.")
    parser.add_argument("--memory-dir", default=str(MEMORY_DIR), help="Directory for run outputs (default: research_memory/pico).")
    parser.add_argument("--output", default="", help="Optional JSONL output path.")
    return parser


def main(argv=None):
    global MEMORY_DIR, OUTPUT_FILE
    args = build_arg_parser().parse_args(argv)
    if args.memory_dir != str(MEMORY_DIR):
        MEMORY_DIR = Path(args.memory_dir)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE = str(output_path)
    else:
        _ensure_output_file()
    log("=" * 60)
    log(f"PICO FRANKENSTEIN | {len(SEED_TOPICS)} topics | finance_papers: 5.6M")
    log("=" * 60)

    # Load skills from prior runs
    skills = load_skills()
    if any(skills.values()):
        log(f"Loaded skills: { {k: len(v) for k, v in skills.items() if v} }")

    # Inject proven queries from past runs
    proven = get_proven_queries()
    topics = list(SEED_TOPICS)
    if proven:
        topics = proven[:5] + topics  # prepend proven queries
        log(f"Injected {len(proven[:5])} proven queries from past runs")

    results = []
    for i, topic in enumerate(topics, 1):
        try:
            record = run_topic(topic, i, len(topics))
            if record:
                results.append(record)
        except Exception as e:
            log(f"CRASHED on topic {i}: {e}")
            traceback.print_exc()

    log(f"\nCompleted: {len(results)}/{len(topics)} topics")
    log(f"Tokens: {_token_usage}")

    # Synthesis
    if results:
        run_synthesis(results)

    # Consolidation (dream cycle)
    try:
        consolidate(llm_func=llm_call)
        log("Consolidation done")
    except Exception as e:
        log(f"Consolidation: {e}")

    log("=" * 60)
    log("PICO FRANKENSTEIN COMPLETE")
    log("=" * 60)


if __name__ == "__main__":
    main()
