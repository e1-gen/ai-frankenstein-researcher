# Frankenstein — Autonomous Multi-Domain AI Research Engine

**Frankenstein** is a self-learning, mechanism-grounded autonomous research pipeline that turns large literature corpora (2.66M+ arXiv papers, domain corpora, and prior experiment logs) into **falsifiable, compatibility-checked, adversarially critiqued research hypotheses**.

The design goal is not to "generate more ideas" — it is to **spend GPU compute only after multi-hop retrieval, mechanism extraction, citation grounding, compatibility gates, and adversarial critique agree**.

## Architecture — 16-Step Research & Self-Learning Pipeline

Implemented in [`research_only.py`](research_only.py), with domain profiles in [`profiles/`](profiles/), retrieval engines in [`retrieval/`](retrieval/), persistent self-learning memory in [`memory/`](memory/), and multi-agent critique in [`review/`](review/):

```text
[1-3  RAG]      Multi-hop retrieval: 3 iterations × 6 queries × top-8 papers per query
                over a 2.66M+ paper corpus (up to ~144 candidates per baseline)
                + blind-spot rotation
                   |
[4-6  MECH]     Mechanism extraction -> grounding & citation verification
                   |
[7    HUMAN]    Human-reasoning RAG (how authors actually iterated on frontier baselines)
                   |
[8-10 IDEA]     Hypothesis triplet (safe / bold / moonshot)
                + Compatibility gate (artifact size, wall-clock budget, production contracts)
                + Adversarial critique ({score: 0-100, verdict: keep | revise | discard})
                   |
[11   LEARN]    Persist run record -> extract reusable search / review / experiment skills
                   |
[12-15 SYNTH]   Cross-hypothesis synthesis, orthogonality detection & unexplored directions
                   |
[16   DREAM]    Dream consolidation: rewrite Compiled Truth from append-only Timeline,
                surface cross-technique patterns & flag contradictions
```

### Self-Learning Memory Loop (`memory/self_learn.py`)

Inspired by Hermes Agent and gbrain:

1. **Skill extraction** — records which search queries, critique flags, and experimental setups yielded verified gains.
2. **Knowledge compilation** — maintains a rewritable `Compiled Truth` section backed by an append-only `Timeline` of experimental receipts.
3. **Dream consolidation** — reconciles stale beliefs against accumulated evidence and flags contradictions before the next research cycle.

## Proven Across 5 Research Domains

| Domain | Evidence Corpus | Production / Measured Outcome |
|---|---|---|
| **Embedding-Serving Acceleration (`TEI`)** | arXiv ML/Systems + prior experiment receipts | Guided the **3.44x end-to-end speedup** (`115.82s -> 33.71s` on 10,000 US legal cases, 86,361 chunks, byte-identical output) in [`e1-gen/tei-legal-fork`](https://github.com/e1-gen/tei-legal-fork) |
| **OpenAI Parameter Golf (Tiny LMs)** | 2.66M+ arXiv papers, competition PRs & logs | Generated 87 grounded hypotheses across 22 frontier baselines; fed into [`e1-gen/parameter-golf`](https://github.com/e1-gen/parameter-golf) (**PR #1685**) |
| **Quantitative Finance (`PICO`)** | 6.33M+ finance paper chunks (E5/Turbo4 API) | Small-capital, fee-aware trading hypotheses with adversarial survivorship/capacity critique |
| **Legal RAG & Reranker Research** | Legal retrieval benchmarks + arXiv IR papers | Guided multi-stage hybrid retrieval, RRF fusion, and cross-encoder experiments across 200M+ legal vectors |
| **Autonomous Engineering Workflows** | Domain specifications & verification harnesses | Structured hypothesis -> deterministic gate -> adversarial review loops |

## Repository Structure

| Path | Responsibility |
|---|---|
| `research_only.py` | Core 16-step multi-hop retrieval, mechanism grounding, critique & synthesis pipeline |
| `iterate.py` | Autonomous iterative hypothesis -> staged experiment contract loop with persistent memory |
| `run_tei.py`, `profiles/tei*.py` | Embedding-serving speedup research profile (deterministic gates, no implicit GPU launches) |
| `run_pico.py`, `profiles/pico.py` | Quantitative finance & small-capital strategy research profile |
| `retrieval/` | Pluggable retrieval backends (`DirectQdrantBackend`, `MyBaseBackend`, `PicoBackend`, `CombinedBackend`), 3-hop query expansion, reflection & catalog hydration |
| `memory/` | JSONL & Qdrant research memory, skill extraction, compiled truth, dream consolidation & TEI ledger |
| `review/` | Adversarial peer review & meta-review coordinator |
| `tools/param_calc.py` | Exact parameter count and quantized artifact budget calculator |
| `tests/` | Offline unit tests covering backends, catalog hydration, blind-spot rotation, skills, and profiles |

## Quick Start

Requirements: Python 3.10+, `requests`, `qdrant-client`.

```bash
git clone https://github.com/e1-gen/ai-frankenstein-researcher.git
cd ai-frankenstein-researcher
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the offline test suite (no external services or API keys required):

```bash
python3 -m unittest discover -s tests -v
# or, using pyproject.toml (pythonpath = ["."]):
pytest -q
```

Inspect CLI entry points:

```bash
python3 research_only.py --help
python3 run_tei.py --help
python3 iterate.py --help
python3 run_pico.py --help
python3 perform_review.py --help
```

### Running Live Research

Configure an evidence backend and an OpenAI-compatible LLM key via environment variables:

```bash
export BACKEND=qdrant                    # default is mybase (HTTP search API)
export QDRANT_HOST=127.0.0.1
export QDRANT_PORT=6333
export ARXIV_COLLECTION=arxiv_robotics
export LLM_PROVIDER=openrouter          # or grok
export OPENROUTER_API_KEY=...           # or GROK_API_KEY
python3 research_only.py --mode frontier --top-n 12 --synthesize
```

`research_only.py` reads one JSON object per line from `submissions_parsed_v3.jsonl` by default; pass `--submissions /path/to/file.jsonl` to use another input file. For MyBase retrieval, set `MYBASE_SEARCH_URL` (default `http://127.0.0.1:26337/search`).

For embedding-serving (`TEI`) research against an HTTP corpus search API:

```bash
export MYBASE_SEARCH_URL=http://127.0.0.1:26337/search
export TEI_FORK_PATH=/path/to/tei-legal-fork   # must contain prior TEI report docs
export OPENROUTER_API_KEY=...                   # or GROK_API_KEY for LLM synthesis
export MYBASE_ROOT=/path/to/mybase            # optional prior benchmark reports
python3 run_tei.py --discover --synthesize --critic
```

> **Safety by design:** Research runners strictly gather evidence, synthesize, and critique. GPU training and index mutations are never launched implicitly; experiment contracts are staged locally for explicit human authorization.

## License

MIT License — see [`LICENSE`](LICENSE).
