#!/usr/bin/env python3
"""
Research-only pipeline for competitor submissions.

Frontier mode goals:
- focus on strongest leaderboard entries instead of all submissions
- keep broad paper retrieval, but rank/structure papers before hypothesis generation
- inject challenge constraints directly into prompts
- produce shortlist-friendly records instead of noisy raw dumps
"""
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

# Must run from parameter-golf repo dir
sys.path.insert(0, str(Path(__file__).parent))

from retrieval import MultiHopSearcher, create_backend
from memory.self_learn import (
    extract_skills, load_skills, get_proven_queries, get_knowledge_summary,
    update_knowledge_from_record, consolidate,
)

SUBMISSIONS_FILE = "submissions_parsed_v3.jsonl"
LOG_FILE = "/tmp/research_only.log"

# LLM config
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "grok")
LLM_MODEL = os.environ.get("LLM_MODEL", "")
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")

def _get_llm_config():
    if LLM_PROVIDER == "openrouter":
        return OPENROUTER_KEY, "https://openrouter.ai/api/v1/chat/completions", LLM_MODEL or "z-ai/glm-5.1"
    return os.environ.get("GROK_API_KEY", ""), "https://api.x.ai/v1/chat/completions", LLM_MODEL or "grok-4-1-fast-reasoning"

_PRICING = {"grok": (0.20, 0.50), "z-ai/glm-5.1": (0.95, 3.15), "qwen/qwen3.6-plus": (0.33, 1.95)}
_token_usage = {"input": 0, "output": 0, "calls": 0}

def _track_tokens(resp_json):
    usage = resp_json.get("usage", {})
    _token_usage["input"] += usage.get("prompt_tokens", 0)
    _token_usage["output"] += usage.get("completion_tokens", 0)
    _token_usage["calls"] += 1

def _llm_post(messages, max_tokens=4000, temperature=0.15, timeout=90, retries=3):
    """LLM call with retry on empty/null response."""
    import requests as _req, time as _time
    _api_key, _api_url, _model = _get_llm_config()
    if not _api_key:
        required = "OPENROUTER_API_KEY" if LLM_PROVIDER == "openrouter" else "GROK_API_KEY"
        raise RuntimeError(f"{required} is required for external LLM mode")
    for attempt in range(retries):
        try:
            resp = _req.post(_api_url,
                headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
                json={"model": _model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
                timeout=timeout)
            resp.raise_for_status()
            _resp_data = resp.json()
            _track_tokens(_resp_data)
            result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if result:
                return result
            # Empty response — retry
            if attempt < retries - 1:
                _time.sleep(3)
        except Exception as e:
            if attempt < retries - 1:
                _time.sleep(3)
            else:
                raise
    return ""  # all retries exhausted

def get_token_summary():
    t = _token_usage
    _, _, model = _get_llm_config()
    p = _PRICING.get(model, _PRICING.get(LLM_PROVIDER, (1.0, 3.0)))
    cost = t["input"] / 1e6 * p[0] + t["output"] / 1e6 * p[1]
    total = cost
    return f"Tokens: {t['input']:,} in + {t['output']:,} out | ${cost:.4f} ({t['calls']} calls, {model})"
TOP_N = 12
SEARCH_QUERIES_PER_SUBMISSION = 6
PAPERS_PER_QUERY = 8
MAX_PAPERS_FOR_PROMPT = 24
MAX_EXPLORATORY_PAPERS = 24
DEFAULT_MODE = "frontier"
DEFAULT_OUTPUT = "research_memory/competitor_analysis.jsonl"
MECHANISM_OUTPUT = "research_memory/moonshot_mechanisms.jsonl"
SUBMISSION_MECHANICS_OUTPUT = "research_memory/submission_mechanics.jsonl"
PAPER_MECHANISMS_OUTPUT = "research_memory/paper_mechanisms.jsonl"
MECHANISM_VERIFIER_OUTPUT = "research_memory/mechanism_verifier.jsonl"
MATCHING_CONFIDENCE_OUTPUT = "research_memory/matching_confidence.jsonl"
MECHANISM_BANK_OUTPUT = "research_memory/mechanism_bank.jsonl"

DOMAIN_KEYWORDS = {
    "lm_core": {
        "language model", "transformer", "autoregressive", "llm", "byte", "token", "attention",
        "gpt", "compression", "quantization", "tokenizer", "embedding", "test-time", "ttt",
        "recurrence", "residual", "gptq", "qat", "mixed precision", "efficient transformer",
    },
    "competition": {
        "small", "tiny", "compact", "efficient", "low-bit", "int8", "int6", "int4",
        "parameter sharing", "depth recurrence", "parallel residual", "calibration", "adaptation",
    },
    "off_domain": {
        "quantum", "optical", "wireless", "mimo", "radar", "satellite", "channel equalization",
        "image", "vision-only", "diffusion image", "medical imaging", "fault-tolerant",
    },
}

# Retrospective blind spots from the final Parameter Golf record lineage.
# The old query builder mostly expanded techniques already named in a PR.  That
# is useful for mechanism grounding, but it creates confirmation bias: CaseOps,
# AsymLogit, BOS-boundary correctness and selective TTT masks were found by
# looking outside the current architecture's vocabulary.  Reserve query budget
# for these orthogonal surfaces on every frontier run.
BLIND_SPOT_QUERIES = (
    "lossless reversible text preprocessing tokenizer capitalization case factorization language model",
    "output logit parameterization asymmetric calibration language model compression",
    "document boundary BOS EOS tokenizer correctness packed sequence language model",
    "selective parameter update masks test-time training attention qkv language model",
    "kernel fusion cross entropy training throughput tiny language model",
)


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def parse_bpb(text: str) -> float | None:
    if not text:
        return None
    m = re.search(r"(?:val[_ ]bpb|bpb)\s*[:=]?\s*([0-9]+\.[0-9]+)", text, re.I)
    return float(m.group(1)) if m else None


def choose_frontier_submissions(submissions, top_n=TOP_N):
    ranked = []
    for sub in submissions:
        joined = " ".join(str(sub.get(k, "")) for k in ["bpb", "name", "description", "submission"])
        bpb = parse_bpb(joined)
        sub = dict(sub)
        sub["parsed_bpb"] = bpb if bpb is not None else 999.0
        ranked.append(sub)
    ranked.sort(key=lambda s: (s["parsed_bpb"], s.get("submission", "")))

    chosen = []
    seen = set()
    for sub in ranked:
        key = (sub.get("name", ""), sub.get("parsed_bpb"))
        if key in seen:
            continue
        seen.add(key)
        chosen.append(sub)
        if len(chosen) >= top_n:
            break
    return chosen


def extract_search_query(submission):
    """Legacy single query extractor kept as fallback."""
    tech = submission.get("name", "") or submission.get("technique_summary", "")
    clean = re.sub(r'(?i)^(record|non[- ]record|submission)[:\s]*', '', tech)
    clean = re.sub(r'20[0-9]{2}-[0-9]{2}-[0-9]{2}[_A-Za-z]*', '', clean)
    clean = re.sub(r'val[_ ]?bpb[:\s]*[0-9.]+', '', clean, flags=re.IGNORECASE)
    clean = re.sub(r'BPB [0-9.]+:?', '', clean)
    clean = re.sub(r'arXiv:[0-9.]+', '', clean)
    clean = re.sub(r'PR\s*#?\d+', '', clean)
    clean = re.sub(r'\([^)]*\)', '', clean)
    clean = re.sub(r'[^a-zA-Z0-9 +/-]', ' ', clean)
    clean = ' '.join(clean.split())[:120]
    if len(clean) < 10:
        clean = submission.get("submission", "tiny language model compression")
    return clean


def canonicalize_techniques(text: str):
    lowered = text.lower()
    mapped = []
    rules = [
        ("sp8192", "sentencepiece 8192 tokenizer language model compression"),
        ("sp4096", "sentencepiece 4096 tokenizer language model compression"),
        ("sp1024", "sentencepiece 1024 tokenizer language model compression"),
        ("pre-quant", "pre-quantization test-time training language models"),
        ("ttt", "test-time training language model adaptation"),
        ("legal ttt", "score-first legal test-time training language models"),
        ("score-first", "score-first test-time training language models"),
        ("slot", "hidden-state optimization eval-time adaptation language models"),
        ("recur", "depth recurrence parameter sharing transformers"),
        ("parallel residual", "parallel residual transformer architecture"),
        ("qk", "attention qk gain transformer stability"),
        ("gptq", "gptq quantization calibration compact language models"),
        ("sdclip", "quantization clipping calibration compact language models"),
        ("xsa", "cross-layer state aggregation transformer language models"),
        ("bigramhash", "hashed n-gram embeddings language models"),
        ("smeargate", "embedding mixing local context language models"),
        ("ema", "exponential moving average training language models quantization"),
        ("int6", "int6 quantization language models"),
        ("int8", "int8 quantization language models"),
        ("mixed", "mixed precision quantization language models"),
    ]
    for needle, canonical in rules:
        if needle in lowered:
            mapped.append(canonical)
    return mapped


def build_search_queries(submission):
    base_name = submission.get("name", "")
    description = submission.get("description", "")[:2500]
    main_query = extract_search_query(submission)
    canonical = canonicalize_techniques(base_name + "\n" + description)
    queries = [
        main_query,
        f"{main_query} tiny language model compression",
    ]
    queries.extend(canonical)

    if any("recurrence" in q for q in canonical) or "recur" in (base_name + description).lower():
        queries.append("depth recurrence parameter sharing transformers compact language models")
    if "ttt" in (base_name + description).lower():
        queries.append("test-time training adaptation compact language models quantization")
    if any(x in (base_name + description).lower() for x in ["gptq", "quant", "sdclip", "int6", "int8"]):
        queries.append("post-training quantization calibration compact language models gptq")

    # Keep at least two slots for discovery outside the techniques already
    # present in the submission.  Rotate the five axes deterministically so a
    # frontier batch covers all of them without doubling retrieval cost.
    sid = str(submission.get("submission", ""))
    offset = sum(ord(ch) for ch in sid) % len(BLIND_SPOT_QUERIES)
    blind_spots = [
        BLIND_SPOT_QUERIES[(offset + i) % len(BLIND_SPOT_QUERIES)]
        for i in range(2)
    ]

    deduped = []
    seen = set()
    for q in queries:
        q = " ".join(q.split())[:160].strip()
        if len(q) < 8:
            continue
        k = q.lower()
        if k in seen:
            continue
        seen.add(k)
        deduped.append(q)
    technique_budget = max(1, SEARCH_QUERIES_PER_SUBMISSION - len(blind_spots))
    selected = deduped[:technique_budget]
    for q in blind_spots:
        if q.lower() not in {x.lower() for x in selected}:
            selected.append(q)
    return selected[:SEARCH_QUERIES_PER_SUBMISSION]


def score_paper_relevance(title: str, query_text: str = "") -> dict:
    text = f"{title} {query_text}".lower()
    score = 0
    hits = []
    for kw in DOMAIN_KEYWORDS["lm_core"]:
        if kw in text:
            score += 2
            hits.append(kw)
    for kw in DOMAIN_KEYWORDS["competition"]:
        if kw in text:
            score += 1
            hits.append(kw)
    penalties = []
    for kw in DOMAIN_KEYWORDS["off_domain"]:
        if kw in text:
            score -= 3
            penalties.append(kw)
    return {
        "score": score,
        "hits": sorted(set(hits))[:8],
        "penalties": sorted(set(penalties))[:6],
    }


def dedupe_and_rank_papers(papers, query_bundle):
    merged = {}
    for paper in papers:
        title = paper.get("title", "") if isinstance(paper, dict) else str(paper)
        key = (paper.get("arxiv_id") if isinstance(paper, dict) else None) or title.lower()
        rel = score_paper_relevance(title, query_bundle)
        candidate = {
            **paper,
            "relevance": rel["score"],
            "relevance_hits": rel["hits"],
            "relevance_penalties": rel["penalties"],
        }
        prev = merged.get(key)
        prev_score = (prev or {}).get("relevance", -999)
        if prev is None or candidate["relevance"] > prev_score or candidate.get("score", 0) > prev.get("score", 0):
            merged[key] = candidate
    ranked = sorted(
        merged.values(),
        key=lambda p: (-p.get("relevance", 0), -float(p.get("score", 0) or 0), p.get("title", "")),
    )
    focused = [p for p in ranked if p.get("relevance", 0) >= 1][:MAX_PAPERS_FOR_PROMPT]
    exploratory = [p for p in ranked if p not in focused][:MAX_EXPLORATORY_PAPERS]
    return ranked, focused, exploratory


def build_paper_context(focused, exploratory):
    def fmt(p):
        title = p.get("title", "?")
        abstract = p.get("abstract", "")[:400]
        rel = p.get("relevance", 0)
        hits = ", ".join(p.get("relevance_hits", [])[:4]) or "none"
        line = f"- {title} | relevance={rel} | hits={hits}"
        if abstract and len(abstract) > 20:
            line += f"\n  Abstract: {abstract}"
        return line

    focused_text = "\n".join(fmt(p) for p in focused) if focused else "- none"
    exploratory_text = "\n".join(fmt(p) for p in exploratory) if exploratory else "- none"
    return focused_text, exploratory_text



# --- param calculator integration ---
try:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'tools'))
    from param_calc import Spec, total_params, BYTES
    _PARAM_CALC_OK = True
except Exception:
    _PARAM_CALC_OK = False

def verify_config_fits(cfg, budget_mb=16, dtype="fp16"):
    """Verify a proposed config fits budget. Returns (fits, actual_mb, feedback_str)."""
    if not _PARAM_CALC_OK or not cfg or not isinstance(cfg, dict):
        return True, None, None
    try:
        allowed = set(Spec.__dataclass_fields__.keys())
        clean = {k: v for k, v in cfg.items() if k in allowed}
        sp = Spec(**clean)
        t = total_params(sp)
        mb = t["TOTAL_params"] * BYTES[dtype] / 1024 / 1024
        fits = mb <= budget_mb
        fb = f"config={clean} → {t['TOTAL_params']:,} params × {BYTES[dtype]}B ({dtype}) = {mb:.2f} MB / {budget_mb} MB. " + ("FITS ✅" if fits else f"EXCEEDS by {mb-budget_mb:.2f} MB — REVISE to reduce dim/n_layers/expert_dim/n_experts.")
        return fits, round(mb, 2), fb
    except Exception as e:
        return True, None, f"verify_config_fits error: {e}"




def verify_and_revise_idea_pack(idea_pack_text, original_prompt, max_retries=2):
    """Parse idea pack JSON, verify configs via calc; if violations, ask LLM to revise."""
    if not _PARAM_CALC_OK:
        return idea_pack_text
    import json as _j
    try:
        ip = _j.loads(idea_pack_text) if isinstance(idea_pack_text, str) else idea_pack_text
    except Exception:
        return idea_pack_text  # not JSON, skip
    for attempt in range(max_retries + 1):
        violations = []
        for kind in ("safe_idea", "bold_idea", "moonshot_idea"):
            idea = ip.get(kind) or {}
            cfg = idea.get("config")
            if not cfg or not isinstance(cfg, dict):
                continue
            fits, mb, fb = verify_config_fits(cfg, budget_mb=16, dtype=cfg.get("dtype","fp16"))
            idea["verified_mb"] = mb
            idea["config_fits_16mb"] = fits
            if not fits:
                violations.append(f"{kind}: {fb}")
        if not violations:
            return _j.dumps(ip, ensure_ascii=False)
        if attempt >= max_retries:
            return _j.dumps(ip, ensure_ascii=False)
        # Revise
        feedback = "Your previous response had config violations:\n" + "\n".join(violations) + "\n\nReturn the SAME JSON schema with revised configs that fit 16MB budget."
        try:
            revised = generate_hypothesis(original_prompt + "\n\n" + feedback)
            ip = _j.loads(revised)
        except Exception:
            return _j.dumps(ip, ensure_ascii=False)
    return _j.dumps(ip, ensure_ascii=False)

def build_hypothesis_prompt(submission, query_bundle, focused, exploratory):
    name = submission["submission"]
    bpb = submission.get("parsed_bpb") or submission.get("val_bpb") or submission.get("bpb") or "?"
    technique = submission.get("name", "")[:400]
    description = submission.get("description", "")[:2500]
    focused_text, exploratory_text = build_paper_context(focused, exploratory)
    queries_text = "\n".join(f"- {q}" for q in query_bundle)

    return f"""You are a research planner for the OpenAI Parameter Golf challenge.

Challenge constraints you MUST respect:
- Optimize bits-per-byte (BPB) for a tiny language model.
- Record track target: <=16MB artifact, <=10 minutes training on 8xH100.
- Prefer ideas compatible with current frontier stacks instead of total rewrites, unless explicitly proposing a moonshot.
- Ignore unrelated papers/domains even if retrieved.
- Do NOT suggest quantum, optical communications, vision-only, or other off-domain ideas unless directly applicable to compact language models.

Mandatory anti-confirmation-bias audit before proposing ideas:
1. DATA REPRESENTATION — reversible transforms, tokenizer fragmentation, byte accounting.
2. OUTPUT GEOMETRY — logit parameterization, calibration, asymmetric transforms.
3. CORRECTNESS EDGES — BOS/EOS, document boundaries, packing, empty/short documents.
4. ADAPTATION SCOPE — which exact parameters/tokens/windows TTT should update or freeze.
5. SYSTEMS BUDGET — kernels, fusion, compilation and seconds that can be reinvested in steps.
6. COMPRESSION ERROR — which tensors/outliers need mixed precision or low-rank correction.

Do not merely restate a technique already present in the submission or a cited PR.
For every idea distinguish `inherited_mechanisms` from the genuinely
`proposed_new_mechanism`. Prefer the smallest ablatable diff that could move
BPB over a fashionable total rewrite. A novel data transform, output mapping,
boundary fix or update mask is as valuable as a new neural block.

Submission under analysis:
- Submission: {name}
- Current BPB: {bpb}
- Title/Technique summary: {technique}
- Description excerpt:
{description}

Search queries used:
{queries_text}

Focused papers (best ranked, most likely relevant):
{focused_text}

Exploratory papers (broader context, may contain noise):
{exploratory_text}

Return JSON only with this schema (config objects verified via tools/param_calc.py):

IMPORTANT: for each idea, include a "config" object with the architectural parameters you propose (dim, layers, attn_type, etc.).
The system verifies via exact param calculator — if your config exceeds 16MB budget, you will be asked to revise with specific feedback.
Only fill fields relevant to your architecture; omit the "config" key entirely if your idea is training-only (no new params).
{{
  "safe_idea": {{
    "keep": ["existing parts of the submission to preserve"],
    "inherited_mechanisms": ["already known/present mechanisms; not prediction credit"],
    "proposed_new_mechanism": "single new mechanism this hypothesis is actually betting on",
    "discovery_axis": "data_representation|output_geometry|correctness_edges|adaptation_scope|systems_budget|compression_error|architecture",
    "change": ["1-3 concrete low-risk changes to test"],
    "hypothesis": "one concise safe improvement hypothesis grounded in Parameter Golf constraints",
    "why": "why this might improve BPB specifically in this competition",
    "expected_delta_bpb": "conservative BPB gain estimate like -0.001 to -0.006",
    "implementation_effort": "low|medium|high",
    "competition_fit": "why it still fits the 16MB/10min regime",
    "confidence": "low|medium|high",
    "useful_references": ["titles of directly relevant papers only"],
    "warnings": ["specific reasons this could fail"]
    ,"minimal_ablation": "one controlled A/B diff with metric and stop condition"
  }},
  "bold_idea": {{
    "keep": ["existing parts of the submission to preserve"],
    "inherited_mechanisms": ["already known/present mechanisms; not prediction credit"],
    "proposed_new_mechanism": "single new mechanism this hypothesis is actually betting on",
    "discovery_axis": "data_representation|output_geometry|correctness_edges|adaptation_scope|systems_budget|compression_error|architecture",
    "change": ["1-3 medium-risk changes combining two distinct mechanisms"],
    "hypothesis": "one concise bold hypothesis combining orthogonal gains",
    "why": "why this may unlock more than a tiny tuning gain",
    "expected_delta_bpb": "plausible BPB gain estimate like -0.003 to -0.012",
    "implementation_effort": "low|medium|high",
    "competition_fit": "why it may still fit the 16MB/10min regime",
    "confidence": "low|medium|high",
    "useful_references": ["titles of directly relevant papers only"],
    "warnings": ["specific reasons this could fail"]
    ,"minimal_ablation": "one controlled A/B diff with metric and stop condition"
  }},
  "moonshot_idea": {{
    "keep": ["existing parts of the submission to preserve if any"],
    "inherited_mechanisms": ["already known/present mechanisms; not prediction credit"],
    "proposed_new_mechanism": "single new mechanism this hypothesis is actually betting on",
    "discovery_axis": "data_representation|output_geometry|correctness_edges|adaptation_scope|systems_budget|compression_error|architecture",
    "change": ["1-3 high-risk/high-reward changes"],
    "hypothesis": "one concise frontier-breaking hypothesis",
    "why": "why the current leaderboard may be underexploring this axis",
    "expected_delta_bpb": "speculative but bounded estimate like -0.005 to -0.03",
    "implementation_effort": "low|medium|high",
    "competition_fit": "how this could still be made legal under 16MB/10min constraints",
    "confidence": "low|medium|high",
    "useful_references": ["titles of directly relevant papers only"],
    "warnings": ["specific reasons this could fail"],
    "minimal_validation_test": "smallest controlled A/B experiment that would prove signs-of-life"
  }}
}}
"""


def extract_submission_mechanics(submission):
    import os
    import requests as _req
    import json as _json

    _api_key, _api_url, _model = _get_llm_config()
    title = submission.get("name", "")[:500]
    desc = submission.get("description", "")[:2500]
    sub_id = submission.get("submission", "")
    prompt = f"""Extract mechanics present in this Parameter Golf submission itself.

Submission id: {sub_id}
Title/summary:
{title}

Description excerpt:
{desc}

Return JSON only with this schema (config objects verified via tools/param_calc.py):

IMPORTANT: for each idea, include a "config" object with the architectural parameters you propose (dim, layers, attn_type, etc.).
The system verifies via exact param calculator — if your config exceeds 16MB budget, you will be asked to revise with specific feedback.
Only fill fields relevant to your architecture; omit the "config" key entirely if your idea is training-only (no new params).
{{
  "submission_mechanics": [
    {{
      "mechanic_name": "short name",
      "family": "representation|architecture|training_objective|adaptation|compression|evaluation_path",
      "present_in_submission": true,
      "confidence": "low|medium|high",
      "evidence_text": "short quote or paraphrase from the submission text",
      "why_it_matters": "why this mechanic matters for BPB/performance"
    }}
  ]
}}

Rules:
- Only include mechanics actually present in the submission.
- Do not infer speculative future improvements here.
- Prefer precise mechanics like recurrence, TTT, SLOT, quantization, n-gram mixer, tokenizer choice, weight tying, etc.
"""
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Extract only mechanics explicitly present in the submission."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.1,
        },
        timeout=90,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    raw = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not raw:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            raw = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if raw: break
            _t.sleep(3)
    try:
        payload = _extract_json_object(raw)
    except Exception:
        return _json.dumps({"submission_mechanics": [], "error": "parse_error"}, ensure_ascii=False)
    mechs = payload.get('submission_mechanics')
    if not isinstance(mechs, list):
        return _json.dumps({"submission_mechanics": [], "error": "schema_invalid"}, ensure_ascii=False)
    return _json.dumps(payload, ensure_ascii=False)


def save_submission_mechanics(submission, submission_mechanics_text, path=SUBMISSION_MECHANICS_OUTPUT):
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": submission.get("submission"),
        "bpb": submission.get("parsed_bpb") or submission.get("bpb"),
        "submission_mechanics": submission_mechanics_text,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_paper_mechanisms(submission, focused_papers, exploratory_papers):
    import os
    import requests as _req
    import json as _json

    _api_key, _api_url, _model = _get_llm_config()
    title = submission.get("name", "")[:300]
    desc = submission.get("description", "")[:1800]
    focused_text = "\n".join(f"- {p}" for p in focused_papers[:24]) or "- none"
    exploratory_text = "\n".join(f"- {p}" for p in exploratory_papers[:24]) or "- none"
    prompt = f"""Extract reusable paper-derived mechanisms for Parameter Golf moonshot research.

Submission title:
{title}

Submission description excerpt:
{desc}

Focused papers:
{focused_text}

Exploratory papers:
{exploratory_text}

Return JSON only with this schema (config objects verified via tools/param_calc.py):

IMPORTANT: for each idea, include a "config" object with the architectural parameters you propose (dim, layers, attn_type, etc.).
The system verifies via exact param calculator — if your config exceeds 16MB budget, you will be asked to revise with specific feedback.
Only fill fields relevant to your architecture; omit the "config" key entirely if your idea is training-only (no new params).
{{
  "core_paper_mechanisms": [
    {{
      "mechanism_name": "short name",
      "family": "representation|architecture|training_objective|adaptation|compression|evaluation_path",
      "direct_mechanism_source": "paper title that directly describes this mechanism",
      "indirect_supporting_reference": "",
      "grounding": "direct",
      "what_it_does": "one sentence",
      "why_relevant_to_submission": "one sentence"
    }}
  ],
  "supporting_paper_mechanisms": [
    {{
      "mechanism_name": "short name",
      "family": "...",
      "direct_mechanism_source": "",
      "indirect_supporting_reference": "paper title that inspired this",
      "grounding": "indirect",
      "what_it_does": "one sentence",
      "why_relevant_to_submission": "one sentence"
    }}
  ]
}}

Rules:
- core = paper directly describes the mechanism. supporting = paper is adjacent inspiration.
- Return 3-8 core mechanisms and 2-5 supporting mechanisms.
- CRITICAL: You MUST return at least 3 core and 2 supporting mechanisms. NEVER return empty arrays.
- If no paper is a perfect direct match, use the CLOSEST matches. Imperfect grounding is better than empty output.
- For each mechanism, pick the single best paper from the list above as source.
- Use wording from the submission when possible so mechanism names stay anchored.
"""
    last_err = None
    for attempt in range(2):
        try:
            resp = _req.post(
                _api_url,
                headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
                json={
                    "model": _model,
                    "messages": [
                        {"role": "system", "content": "Return strict JSON. Extract paper-derived mechanisms, not summaries. Reject off-domain papers. Obey the schema exactly."},
                        {"role": "user", "content": prompt if attempt == 0 else prompt + "\n\nYour previous answer violated schema. Return ONLY valid JSON with all required fields."},
                    ],
                    "max_tokens": 6000,
                    "temperature": 0.15,
                },
                timeout=90,
            )
            resp.raise_for_status()
            _resp_data = resp.json(); _track_tokens(_resp_data)
            raw = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if not raw:
                import time as _t; _t.sleep(3)
                continue
            payload = _extract_json_object(raw)
            payload = _normalize_mechanisms_payload(payload)
            ok, reason = _validate_mechanisms_payload(payload)
            if ok:
                return _json.dumps(payload, ensure_ascii=False)
            # Relaxed fallback: old format
            if payload.get("mechanisms") and isinstance(payload["mechanisms"], list) and len(payload["mechanisms"]) > 0:
                payload["core_paper_mechanisms"] = payload.pop("mechanisms")
                payload["supporting_paper_mechanisms"] = []
                for m in payload["core_paper_mechanisms"]:
                    m.setdefault("grounding", "indirect")
                    m.setdefault("direct_mechanism_source", "")
                    m.setdefault("indirect_supporting_reference", m.get("source_paper", "unknown"))
                    m.setdefault("what_it_does", m.get("description", ""))
                    m.setdefault("why_relevant_to_submission", "")
                payload = _normalize_mechanisms_payload(payload)
                ok2, _ = _validate_mechanisms_payload(payload)
                if ok2:
                    return _json.dumps(payload, ensure_ascii=False)
            last_err = f'schema_invalid:{reason}'
        except Exception as e:
            last_err = f'parse_error:{e}'
    return _json.dumps({"core_paper_mechanisms": [], "supporting_paper_mechanisms": [], "error": last_err}, ensure_ascii=False)


def save_paper_mechanisms(submission, paper_mechanisms_text, path=PAPER_MECHANISMS_OUTPUT):
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": submission.get("submission"),
        "bpb": submission.get("parsed_bpb") or submission.get("bpb"),
        "paper_mechanisms": paper_mechanisms_text,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def verify_mechanism_grounding(submission, submission_mechanics_text, paper_mechanisms_text):
    import os
    import requests as _req
    import json as _json

    _api_key, _api_url, _model = _get_llm_config()
    prompt = f"""Verify direct vs indirect grounding for paper mechanisms.

Submission mechanics JSON/text:
{submission_mechanics_text}

Paper mechanisms JSON/text:
{paper_mechanisms_text}

Return JSON only:
{{
  "verified_mechanisms": [
    {{
      "mechanism_name": "name",
      "grounding": "direct|indirect",
      "verdict": "keep|downgrade|discard",
      "reason": "short reason",
      "matching_confidence": "low|medium|high"
    }}
  ]
}}
"""
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Be conservative. Downgrade fake direct grounding."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.1,
        },
        timeout=90,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not _result:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if _result: break
            _t.sleep(3)
    return _result


def save_mechanism_verifier(submission, verifier_text, path=MECHANISM_VERIFIER_OUTPUT):
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": submission.get("submission"),
        "bpb": submission.get("parsed_bpb") or submission.get("bpb"),
        "mechanism_verifier": verifier_text,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def score_matching_confidence(submission, submission_mechanics_text, paper_mechanisms_text, mechanism_verifier_text):
    import os
    import requests as _req

    _api_key, _api_url, _model = _get_llm_config()
    prompt = f"""Score matching confidence between submission mechanics and verified paper mechanisms.

Submission mechanics:
{submission_mechanics_text}

Paper mechanisms:
{paper_mechanisms_text}

Verifier output:
{mechanism_verifier_text}

Return JSON only:
{{
  "matches": [
    {{
      "submission_mechanic": "name",
      "paper_mechanism": "name",
      "matching_confidence": "low|medium|high",
      "reason": "short reason"
    }}
  ],
  "global_summary": {{
    "high_confidence_matches": 0,
    "medium_confidence_matches": 0,
    "low_confidence_matches": 0
  }}
}}
"""
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Be conservative and skeptical of weak matches. High confidence should be rare. If verifier downgraded a mechanism, matching confidence must not be high unless there is explicit evidence in the submission and paper alignment."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.1,
        },
        timeout=90,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not _result:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if _result: break
            _t.sleep(3)
    return _result


def save_matching_confidence(submission, matching_confidence_text, path=MATCHING_CONFIDENCE_OUTPUT):
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": submission.get("submission"),
        "bpb": submission.get("parsed_bpb") or submission.get("bpb"),
        "matching_confidence": matching_confidence_text,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_mechanism_bank(submission, submission_mechanics_text, paper_mechanisms_text, mechanism_verifier_text, matching_confidence_text):
    import os
    import requests as _req

    _api_key, _api_url, _model = _get_llm_config()
    prompt = f"""Build a compact mechanism bank for Frankenstein.

Submission mechanics:
{submission_mechanics_text}

Paper mechanisms:
{paper_mechanisms_text}

Verifier:
{mechanism_verifier_text}

Matching confidence:
{matching_confidence_text}

Return JSON only:
{{
  "mechanism_bank": [
    {{
      "mechanism_name": "name",
      "family": "representation|architecture|training_objective|adaptation|compression|evaluation_path",
      "grounding": "direct|indirect",
      "matching_confidence": "low|medium|high",
      "should_influence_ideas": true,
      "reason": "short reason"
    }}
  ]
}}
"""
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Build a compact bank of mechanisms worth carrying into idea generation."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.1,
        },
        timeout=90,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not _result:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if _result: break
            _t.sleep(3)
    return _result


def save_mechanism_bank(submission, mechanism_bank_text, path=MECHANISM_BANK_OUTPUT):
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": submission.get("submission"),
        "bpb": submission.get("parsed_bpb") or submission.get("bpb"),
        "mechanism_bank": mechanism_bank_text,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def search_human_reasoning(submission, mechanism_bank_text):
    """Layer 7: retrieve author/method reasoning patterns from live MyBase.

    TEI track (owner word 25.10): queries the live MyBase ``:26337`` HTTP API
    for embedding-inference acceleration evidence. The legacy Parameter Golf
    submission chain lookup (dead ``:28003`` embed + ``:26333`` Qdrant) is
    retired; no dead host is contacted.
    """
    import os, json as _json, urllib.request

    mybase_url = os.environ.get("MYBASE_SEARCH_URL", "http://127.0.0.1:26337/search")
    focus = str(submission.get("name", "") or submission.get("family", "") or "")[:200]
    mechanism_hint = str(mechanism_bank_text or "")[:800]
    query_text = (
        "embedding inference acceleration author reasoning distillation "
        "student latency throughput retrieval quality"
    )
    if focus:
        query_text = f"{focus} {query_text}"[:600]

    data = _json.dumps({"query": query_text, "limit": 20}).encode()
    req = urllib.request.Request(mybase_url, data=data, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = _json.loads(r.read())
    papers = payload.get("results") or []

    from collections import defaultdict
    by_year = defaultdict(list)
    for paper in papers:
        year = str(paper.get("published", ""))[:4] or "unknown"
        by_year[year].append(paper)

    lines = []
    lines.append("## Author reasoning patterns for embedding acceleration (live MyBase)\n")
    lines.append(f"Query: {query_text}")
    lines.append(f"Source: {mybase_url} ({len(papers)} papers)\n")
    lines.append("### Most relevant papers:")
    for paper in papers[:10]:
        title = str(paper.get("title", "?"))[:100]
        pid = paper.get("paper_id") or paper.get("document_id") or "?"
        abstract = str(paper.get("abstract", ""))[:220].replace("\n", " ")
        lines.append(f"- {pid}: {title} — {abstract}")
    lines.append("\n### How the reasoning evolved (by year):")
    for year in sorted(by_year)[:8]:
        lines.append(f"\n**{year}** ({len(by_year[year])} papers):")
        for paper in by_year[year][:4]:
            lines.append(f"  - {str(paper.get('title', '?'))[:80]}")
    if mechanism_hint:
        lines.append("\n### Mechanism-bank focus carried into this context:")
        lines.append(mechanism_hint[:800])
    lines.append("\n### Key patterns to extract:")
    lines.append("- Which mechanisms did authors combine, and which combinations failed?")
    lines.append("- What ablations separate real encoder speedups from benchmark artifacts?")
    lines.append("- What quality gates did they use (recall, nDCG, parity)?")

    return "\n".join(lines)


HUMAN_REASONING_OUTPUT = "research_memory/human_reasoning.jsonl"

def save_human_reasoning(submission, human_reasoning_text, path=HUMAN_REASONING_OUTPUT):
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": submission.get("submission"),
        "bpb": submission.get("parsed_bpb") or submission.get("bpb"),
        "human_reasoning": human_reasoning_text,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def score_orthogonality(submission, mechanisms_text, idea_pack_text):
    import os
    import requests as _req

    _api_key, _api_url, _model = _get_llm_config()
    title = submission.get("name", "")[:300]
    prompt = f"""Score orthogonality for Parameter Golf ideas.

Current submission title:
{title}

Mechanisms JSON/text:
{mechanisms_text}

Ideas JSON/text:
{idea_pack_text}

Orthogonality means: is this idea actually attacking a different gain axis than typical current-frontier tweaks (QK gain, GPTQ damping, TTT epoch tuning, EMA tuning)?

Return JSON only:
{{
  "safe_idea": {{"orthogonality": "low|medium|high", "why": "short reason"}},
  "bold_idea": {{"orthogonality": "low|medium|high", "why": "short reason"}},
  "moonshot_idea": {{"orthogonality": "low|medium|high", "why": "short reason"}},
  "global_summary": {{
    "new_gain_axes": ["list of axes actually introduced"],
    "mostly_incremental": true,
    "most_orthogonal": "safe_idea|bold_idea|moonshot_idea"
  }}
}}
"""
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Be skeptical of fake novelty and renamed hyperparameter tuning."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.1,
        },
        timeout=60,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not _result:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if _result: break
            _t.sleep(3)
    return _result




def _extract_json_object(text: str):
    import json as _json, re as _re
    text = text.strip()
    # Strip ```json ... ``` wrapper
    if text.startswith("```"):
        text = _re.sub(r'^```\w*\s*', '', text)
        text = _re.sub(r'\s*```\s*$', '', text)
        text = text.strip()
    try:
        return _json.loads(text)
    except Exception:
        m = _re.search(r'\{.*\}', text, _re.S)
        if not m:
            raise
        return _json.loads(m.group(0))


def _validate_mechanisms_payload(payload):
    if not isinstance(payload, dict):
        return False, 'payload_not_dict'
    mechs = (payload.get('core_paper_mechanisms') or []) + (payload.get('supporting_paper_mechanisms') or [])
    if not isinstance(mechs, list) or not mechs:
        return False, 'paper_mechanisms_missing'
    required = ['mechanism_name','family','grounding','what_it_does','why_relevant_to_submission']
    for i,m in enumerate(mechs):
        if not isinstance(m, dict):
            return False, f'mechanism_{i}_not_dict'
        for k in required:
            if k not in m:
                return False, f'mechanism_{i}_missing_{k}'
        if m.get('grounding') not in ('direct','indirect'):
            return False, f'mechanism_{i}_bad_grounding'
        if m.get('grounding') == 'direct' and not str(m.get('direct_mechanism_source','')).strip():
            return False, f'mechanism_{i}_direct_without_source'
        if m.get('grounding') == 'indirect' and not str(m.get('indirect_supporting_reference','')).strip():
            return False, f'mechanism_{i}_indirect_without_reference'
    return True, 'ok'


def _normalize_mechanisms_payload(payload):
    mechs = (payload.get('core_paper_mechanisms') or []) + (payload.get('supporting_paper_mechanisms') or [])
    for m in mechs:
        if m.get('grounding') == 'direct' and not str(m.get('direct_mechanism_source','')).strip() and str(m.get('source_paper','')).strip():
            m['direct_mechanism_source'] = m['source_paper']
        if m.get('grounding') == 'indirect' and not str(m.get('indirect_supporting_reference','')).strip() and str(m.get('source_paper','')).strip():
            m['indirect_supporting_reference'] = m['source_paper']
        m.pop('source_paper', None)
    return payload

def generate_hypothesis(prompt):
    import os
    import requests as _req

    _api_key, _api_url, _model = _get_llm_config()
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Be skeptical of unrelated papers. Stay inside Parameter Golf constraints."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.2,
        },
        timeout=90,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not _result:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if _result: break
            _t.sleep(3)
    return _result


def critique_hypothesis(submission, hypothesis_text):
    import os
    import requests as _req

    _api_key, _api_url, _model = _get_llm_config()
    prompt = f"""Critique these Parameter Golf ideas.

Submission: {submission.get('submission')}
Title: {submission.get('name','')[:300]}
Ideas JSON/text:
{hypothesis_text}

Return JSON only:
{{
  "safe_idea": {{"score": 0, "verdict": "keep|revise|discard", "prediction_credit": "new|adjacent|none", "reasons": ["short reasons"], "best_parts": ["useful parts"]}},
  "bold_idea": {{"score": 0, "verdict": "keep|revise|discard", "prediction_credit": "new|adjacent|none", "reasons": ["short reasons"], "best_parts": ["useful parts"]}},
  "moonshot_idea": {{"score": 0, "verdict": "keep|revise|discard", "prediction_credit": "new|adjacent|none", "reasons": ["short reasons"], "best_parts": ["useful parts"]}},
  "global_assessment": {{
    "is_relevant": true,
    "is_competition_aware": true,
    "likely_off_domain": false,
    "best_overall": "safe_idea|bold_idea|moonshot_idea",
    "moonshot_is_real": true,
    "blind_spot_coverage": {{"data_representation": false, "output_geometry": false, "correctness_edges": false, "adaptation_scope": false, "systems_budget": false, "compression_error": false}},
    "notes": ["cross-idea observations"]
  }}
}}
"""
    resp = _req.post(
        _api_url,
        headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
        json={
            "model": _model,
            "messages": [
                {"role": "system", "content": "Return strict JSON. Penalize fake novelty, off-domain ideas, illegal challenge ideas, restatements of inherited mechanisms, bundles without a one-change ablation, and unsupported BPB deltas hard. Small data, logit, boundary, masking and systems improvements deserve equal consideration with architecture changes."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6000,
            "temperature": 0.1,
        },
        timeout=60,
    )
    resp.raise_for_status()
    _resp_data = resp.json(); _track_tokens(_resp_data)
    _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
    if not _result:
        import time as _t; _t.sleep(3)
        _body = json.loads(resp.request.body) if isinstance(resp.request.body, bytes) else resp.request.body
        for _retry in range(2):
            resp = _req.post(_api_url, headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"}, json=_body, timeout=90)
            resp.raise_for_status(); _resp_data = resp.json(); _track_tokens(_resp_data)
            _result = (_resp_data["choices"][0]["message"]["content"] or "").strip()
            if _result: break
            _t.sleep(3)
    return _result


def run_research_on_submission(submission, searcher, index, total, output_file):
    name = submission["submission"]
    bpb = submission.get("parsed_bpb", "?")
    query_bundle = build_search_queries(submission)

    log(f"[{index}/{total}] === {name} (BPB {bpb}) ===")
    for q in query_bundle:
        log(f"  Query: {q}")

    # Step 1: Multi-query search
    log("  Step 1/4: Multi-query ArxivGPT search...")
    all_papers = []
    search_errors = []
    hops_seen = []
    for q in query_bundle:
        try:
            search_result = searcher.search(q)
            papers = getattr(search_result, "papers", []) if hasattr(search_result, "papers") else search_result.get("papers", [])
            all_papers.extend(papers)
            hops_seen.append(getattr(search_result, 'max_hops', 0) or 0)
            log(f"    {q[:80]} -> {len(papers)} papers")
        except Exception as e:
            search_errors.append({"query": q, "error": str(e)})
            log(f"    SEARCH FAILED for '{q[:60]}': {e}")

    ranked_papers, focused_papers, exploratory_papers = dedupe_and_rank_papers(all_papers, " ".join(query_bundle))
    log(f"  Aggregated papers: {len(all_papers)} raw, {len(ranked_papers)} unique, {len(focused_papers)} focused")

    # Step 2: Extract submission mechanics
    log("  Step 2/7: Extracting submission mechanics...")
    submission_mechanics_text = None
    try:
        submission_mechanics_text = extract_submission_mechanics(submission)
        save_submission_mechanics(submission, submission_mechanics_text)
        log(f"  Submission mechanics extracted ({len(submission_mechanics_text)} chars)")
    except Exception as e:
        log(f"  Submission mechanics FAILED: {e}")
        submission_mechanics_text = json.dumps({"error": str(e)})

    # Step 3: Extract paper mechanisms
    log("  Step 3/7: Extracting paper mechanisms...")
    paper_mechanisms_text = None
    try:
        # Include abstracts only if they exist in search results
        def _fmt_paper(p):
            t = p.get("title", "?")
            a = p.get("abstract", "")
            return f"{t} — {a[:200]}" if a else t
        paper_mechanisms_text = extract_paper_mechanisms(submission,
            [_fmt_paper(p) for p in focused_papers],
            [_fmt_paper(p) for p in exploratory_papers])
        save_paper_mechanisms(submission, paper_mechanisms_text)
        log(f"  Paper mechanisms extracted ({len(paper_mechanisms_text)} chars)")
    except Exception as e:
        log(f"  Paper mechanism extraction FAILED: {e}")
        paper_mechanisms_text = json.dumps({"error": str(e)})

    # Step 4: Verify mechanism grounding
    log("  Step 4/8: Verifying direct vs indirect grounding...")
    mechanism_verifier_text = None
    try:
        mechanism_verifier_text = verify_mechanism_grounding(submission, submission_mechanics_text, paper_mechanisms_text)
        save_mechanism_verifier(submission, mechanism_verifier_text)
        log(f"  Mechanism verifier produced ({len(mechanism_verifier_text)} chars)")
    except Exception as e:
        log(f"  Mechanism verifier FAILED: {e}")
        mechanism_verifier_text = json.dumps({"error": str(e)})

    # Step 5: Score matching confidence
    log("  Step 5/9: Scoring matching confidence...")
    matching_confidence_text = None
    try:
        matching_confidence_text = score_matching_confidence(submission, submission_mechanics_text, paper_mechanisms_text, mechanism_verifier_text)
        save_matching_confidence(submission, matching_confidence_text)
        log(f"  Matching confidence scored ({len(matching_confidence_text)} chars)")
    except Exception as e:
        log(f"  Matching confidence FAILED: {e}")
        matching_confidence_text = json.dumps({"error": str(e)})

    # Step 6: Build mechanism bank
    log("  Step 6/10: Building mechanism bank...")
    mechanism_bank_text = None
    try:
        mechanism_bank_text = build_mechanism_bank(submission, submission_mechanics_text, paper_mechanisms_text, mechanism_verifier_text, matching_confidence_text)
        save_mechanism_bank(submission, mechanism_bank_text)
        log(f"  Mechanism bank built ({len(mechanism_bank_text)} chars)")
    except Exception as e:
        log(f"  Mechanism bank FAILED: {e}")
        mechanism_bank_text = json.dumps({"error": str(e)})

    # Step 7: Human reasoning search
    log("  Step 7/11: Searching human reasoning patterns...")
    human_reasoning_text = None
    try:
        human_reasoning_text = search_human_reasoning(submission, mechanism_bank_text)
        save_human_reasoning(submission, human_reasoning_text)
        log(f"  Human reasoning context built ({len(human_reasoning_text)} chars)")
    except Exception as e:
        log(f"  Human reasoning search FAILED: {e}")
        human_reasoning_text = ""

    # Step 8: Generate ideas
    log("  Step 8/11: Generating safe/bold/moonshot idea pack...")
    idea_pack = None
    try:
        prompt = build_hypothesis_prompt(submission, query_bundle, focused_papers, exploratory_papers)
        # Inject human reasoning + mechanism bank into prompt
        if human_reasoning_text:
            prompt += f"\n\n{human_reasoning_text}"
        if mechanism_bank_text:
            prompt += f"\n\n## Mechanism bank\n{mechanism_bank_text[:2000]}"
        idea_pack = generate_hypothesis(prompt)
        idea_pack = verify_and_revise_idea_pack(idea_pack, prompt)
        log(f"  Idea pack generated + verified ({len(idea_pack)} chars)")
    except Exception as e:
        log(f"  Idea generation FAILED: {e}")
        idea_pack = json.dumps({"error": str(e), "verdict": "discard"})

    # Step 9: Score orthogonality
    log("  Step 9/11: Scoring orthogonality...")
    orthogonality = None
    try:
        orthogonality = score_orthogonality(submission, paper_mechanisms_text, idea_pack)
        log(f"  Orthogonality scored ({len(orthogonality)} chars)")
    except Exception as e:
        log(f"  Orthogonality scoring FAILED: {e}")
        orthogonality = json.dumps({"error": str(e)})

    # Step 10: Critique ideas
    log("  Step 10/11: Critiquing idea pack...")
    critique = None
    try:
        critique = critique_hypothesis(submission, idea_pack)
        log(f"  Critique generated ({len(critique)} chars)")
    except Exception as e:
        log(f"  Critique FAILED: {e}")
        critique = json.dumps({"error": str(e), "verdict": "revise"})

    # Step 10: Save record
    log("  Step 11/11: Saving to research memory...")
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission": name,
        "bpb": bpb,
        "query_bundle": query_bundle,
        "search_queries": query_bundle,
        "papers_found_raw": len(all_papers),
        "papers_found_unique": len(ranked_papers),
        "focused_papers": [{"title": p.get("title", "?"), "abstract": p.get("abstract", "")[:300]} for p in focused_papers[:MAX_PAPERS_FOR_PROMPT]],
        "exploratory_papers": [{"title": p.get("title", "?"), "abstract": p.get("abstract", "")[:300]} for p in exploratory_papers[:MAX_EXPLORATORY_PAPERS]],
        "submission_mechanics": submission_mechanics_text,
        "paper_mechanisms": paper_mechanisms_text,
        "mechanism_verifier": mechanism_verifier_text,
        "matching_confidence": matching_confidence_text,
        "mechanism_bank": mechanism_bank_text,
        "human_reasoning": human_reasoning_text,
        "orthogonality": orthogonality,
        "idea_pack": idea_pack,
        "hypothesis": idea_pack,
        "critique": critique,
        "search_errors": search_errors,
        "search_hops": max(hops_seen) if hops_seen else 0,
    }
    try:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log(f"  DONE: saved to {output_file}")
    except Exception as e:
        log(f"  Memory save FAILED: {e}")

    # Self-learning: extract skills + update knowledge
    try:
        skills = extract_skills(record)
        if skills:
            log(f"  Skills extracted: {list(skills.keys())}")
        update_knowledge_from_record(record)
    except Exception as e:
        log(f"  Self-learn FAILED (non-fatal): {e}")

    return record


def main():
    import argparse

    global PAPERS_PER_QUERY, SEARCH_QUERIES_PER_SUBMISSION

    parser = argparse.ArgumentParser(description="Frankenstein research pipeline")
    parser.add_argument("--mode", choices=["frontier", "wide"], default=DEFAULT_MODE)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--papers-per-query", type=int, default=PAPERS_PER_QUERY)
    parser.add_argument("--queries-per-submission", type=int, default=SEARCH_QUERIES_PER_SUBMISSION)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--synthesize", action="store_true", help="Run cross-hypothesis synthesis (Steps 12-15) after per-submission analysis")
    parser.add_argument("--synthesize-only", type=str, default="", help="Run synthesis on existing results file (skip per-submission analysis)")
    args = parser.parse_args()

    PAPERS_PER_QUERY = args.papers_per_query
    SEARCH_QUERIES_PER_SUBMISSION = args.queries_per_submission

    # Synthesize-only mode: run Steps 12-15 on existing results
    if args.synthesize_only:
        log("=" * 60)
        log(f"SYNTHESIS-ONLY MODE | input={args.synthesize_only}")
        log("=" * 60)
        existing_results = []
        with open(args.synthesize_only) as f:
            for line in f:
                if line.strip():
                    existing_results.append(json.loads(line))
        log(f"Loaded {len(existing_results)} existing results")
        run_cross_synthesis(existing_results, args.synthesize_only)
        return

    log("=" * 60)
    log(f"FRANKENSTEIN PIPELINE | mode={args.mode} | top_n={args.top_n}")
    log("=" * 60)

    # Self-learning: load accumulated skills
    skills = load_skills()
    skill_counts = {k: len(v) for k, v in skills.items() if v}
    if skill_counts:
        log(f"Loaded skills: {skill_counts}")
    knowledge = get_knowledge_summary()
    if knowledge:
        log(f"Loaded compiled knowledge: {len(knowledge.splitlines())} techniques")

    with open(SUBMISSIONS_FILE) as f:
        submissions = [json.loads(l) for l in f if l.strip()]
    log(f"Loaded {len(submissions)} submissions from {SUBMISSIONS_FILE}")

    selected = choose_frontier_submissions(submissions, top_n=args.top_n) if args.mode == "frontier" else submissions
    log(f"Selected set: {len(selected)} submissions")
    for sub in selected[: min(len(selected), 20)]:
        log(f"  - {sub.get('submission')} | BPB={sub.get('parsed_bpb', '?')} | {sub.get('name','')[:100]}")

    try:
        # TEI track default (owner word 25.10): live MyBase :26337.
        _backend_name = os.environ.get("BACKEND", "mybase")
        if _backend_name in ("direct", "qdrant", "direct_qdrant"):
            import requests as _req
            _embed_url = os.environ.get("BGE_EMBED_URL", "http://127.0.0.1:28003/embed")
            if _embed_url == "http://127.0.0.1:28003/embed" and "BGE_EMBED_URL" not in os.environ:
                raise RuntimeError(
                    "dead BGE embed default :28003 is retired (owner word 25.10); "
                    "use BACKEND=mybase (live :26337) or set BGE_EMBED_URL explicitly")
            _qdrant_port = int(os.environ.get("QDRANT_PORT", "26333"))
            if _qdrant_port in (26333,) and "QDRANT_PORT" not in os.environ:
                raise RuntimeError(
                    "dead Qdrant default :26333 is retired (owner word 25.10); "
                    "use BACKEND=mybase (live :26337) or set QDRANT_PORT explicitly")
            def _bge_embed(text: str):
                r = _req.post(_embed_url, json={"texts": [text[:2000]]}, timeout=30)
                r.raise_for_status()
                return r.json()["embeddings"][0]
            backend = create_backend(
                _backend_name,
                host=os.environ.get("QDRANT_HOST", "127.0.0.1"),
                port=int(os.environ.get("QDRANT_PORT", "26333")),
                collection=os.environ.get("ARXIV_COLLECTION", "arxiv_robotics"),
                embedder=_bge_embed,
            )
        else:
            backend = create_backend(_backend_name)
        searcher = MultiHopSearcher(backend=backend, max_hops=3, top_k_per_query=PAPERS_PER_QUERY)
        log(f"Retrieval initialized: OK (backend={_backend_name})")
    except Exception as e:
        log(f"Search init FAILED: {e}")
        raise

    results = []
    for i, sub in enumerate(selected, 1):
        try:
            if 'parsed_bpb' not in sub:
                joined = ' '.join(str(sub.get(k, '')) for k in ['bpb', 'name', 'description', 'submission'])
                sub = dict(sub)
                parsed = parse_bpb(joined)
                sub['parsed_bpb'] = parsed if parsed is not None else 999.0
            record = run_research_on_submission(sub, searcher, i, len(selected), args.output)
            results.append(record)
        except Exception as e:
            log(f"CRASHED on {sub.get('submission')}: {e}")
            traceback.print_exc()
        log("")

    log("=" * 60)
    log("SUMMARY")
    log(f"Processed: {len(results)}/{len(selected)} submissions")
    log(f"Results in: {args.output}")
    log(get_token_summary())
    log("Recommended output mode: shortlist top 10-15 after manual review of critique scores")
    log("=" * 60)

    # Steps 12-15: Cross-hypothesis synthesis (always runs after full pipeline)
    if results:
        run_cross_synthesis(results, args.output)

    # Self-learning: consolidation (dream cycle)
    try:
        stats = consolidate(llm_func=_llm_post)
        log(f"Consolidation: {stats.get('knowledge_files', 0)} techniques, "
            f"{sum(stats.get('skills_count', {}).values())} total skills")
    except Exception as e:
        log(f"Consolidation FAILED (non-fatal): {e}")


def run_cross_synthesis(results, output_file):
    """Steps 12-15: Collect all ideas, search RAG evidence, synthesize Plan A + Plan B."""
    import urllib.request as _urllib

    log("")
    log("=" * 60)
    log("CROSS-HYPOTHESIS SYNTHESIS (Steps 12-15)")
    log("=" * 60)

    mybase_url = os.environ.get("MYBASE_SEARCH_URL", "http://127.0.0.1:26337/search")

    def _search_mybase(query_text, limit=5):
        # Layer 13 (TEI track, owner word 25.10): live MyBase :26337 HTTP API.
        # The legacy dead path (``:28003`` embed + ``:26333`` Qdrant) is retired.
        data = json.dumps({"query": query_text, "limit": limit}).encode()
        req = _urllib.Request(mybase_url, data=data, method="POST",
            headers={"Content-Type": "application/json"})
        with _urllib.urlopen(req, timeout=60) as r:
            payload = json.loads(r.read())
        return payload.get("results") or []

    # Step 12: Collect all ideas
    log("  Step 12: Collecting all ideas...")
    all_ideas = []
    for rec in results:
        ip = rec.get("idea_pack", "").strip()
        if ip.startswith("```"):
            ip = re.sub(r'^```\w*\s*', '', ip)
            ip = re.sub(r'\s*```\s*$', '', ip)
        try:
            ipd = json.loads(ip)
        except:
            continue
        for kind in ["safe_idea", "bold_idea", "moonshot_idea"]:
            idea = ipd.get(kind, {})
            if idea.get("hypothesis"):
                all_ideas.append({
                    "submission": rec.get("submission", ""),
                    "bpb": rec.get("bpb", ""),
                    "type": kind,
                    "hypothesis": idea["hypothesis"][:300],
                    "delta": idea.get("expected_delta_bpb", "?"),
                    "change": str(idea.get("change", ""))[:200],
                })
    log(f"  Collected {len(all_ideas)} ideas from {len(results)} submissions")

    # Step 13: RAG evidence for key combinations (live MyBase, TEI axes)
    log("  Step 13: Searching live MyBase evidence for combinations...")
    seen_families = []
    for idea in all_ideas:
        text = f"{idea.get('type', '')} {idea.get('hypothesis', '')}"[:120]
        if text and text not in seen_families:
            seen_families.append(text)
    combo_queries = [f"{text} embedding inference acceleration" for text in seen_families[:6]]
    combo_queries += [
        "student distillation sentence embedding retrieval quality latency",
        "token pruning dynamic sparsity transformer encoder inference speedup",
        "quantization kernel fusion embedding encoder throughput benchmark",
        "deduplication reuse cached embeddings corpus throughput",
    ]
    combo_queries = list(dict.fromkeys(combo_queries))[:10]
    combo_evidence = []
    for q in combo_queries:
        try:
            papers = _search_mybase(q, limit=3)
            titles = [f"{p.get('paper_id') or p.get('document_id') or '?'}: {str(p.get('title', '?'))[:60]}" for p in papers]
            combo_evidence.append({"query": q, "papers": titles})
            log(f"    {q[:60]}: {len(titles)} papers")
        except Exception as e:
            log(f"    {q[:60]}: FAILED {e}")
        time.sleep(0.3)

    # Step 14: Synthesis prompt
    log("  Step 14: Running evidence-grounded synthesis...")

    ideas_text = "\n".join(f"#{i+1} [{a['submission']}] ({a['type']}) delta={a['delta']}: {a['hypothesis']}" for i, a in enumerate(all_ideas))
    if len(ideas_text) > 15000:
        ideas_text = ideas_text[:7000] + "\n...[TRUNCATED]...\n" + ideas_text[-7000:]

    evidence_text = "\n".join(f"Combo '{c['query']}': Papers={c['papers'][:2]}" for c in combo_evidence)

    # Step 14 (TEI track, owner word 25.10): embedding-acceleration synthesis.
    # The legacy Parameter Golf prompt (16MB/BPB/PLAN A/B) is retired.
    synthesis_prompt = f"""You are a senior ML-systems architect reviewing TEI embedding-speedup
research. Target: accelerate a production BGE-M3 offline embedding pipeline on a
single NVIDIA A100 40GB (Colab). Report throughput (useful tokens/s), latency
(p50/p95) and retrieval quality (recall@10, nDCG@10, parity) separately. Owner
word 25.10: any measured improvement counts; acceptance/stop thresholds only by
owner word. Separate cited evidence from engineering inference. Keep every
distinct mechanism as a research candidate; the paid queue is a separate,
smaller view (cheap falsification first, CU budget inside owner policy).

HYPOTHESES:
{ideas_text}

LIVE MYBASE COMBINATION EVIDENCE:
{evidence_text}

Return JSON:
{{
  "thesis": "what the measured bottleneck implies",
  "research_candidates": ["all families preserved for research"],
  "experiment_queue": ["families admitted to the paid queue"],
  "portfolios": [{{"families": ["orthogonal family names"], "combined_speedup_floor": 0.0,
    "why_multiplicative": "or why the gains overlap", "test_order": ["cheapest first"]}}],
  "later_candidates": [{{"family": "...", "reason_not_now": "...", "revisit_trigger": "..."}}],
  "open_research_questions": ["facts or new directions for the next cycle"],
  "recommended_research_action": "one cheapest evidence or code-analysis action, no GPU launch"
}}"""

    try:
        import tei_llm
        synthesis_raw = tei_llm.post(
            [
                {"role": "system", "content": "Return strict JSON. Base claims on evidence. Be honest about proven vs speculative."},
                {"role": "user", "content": synthesis_prompt},
            ],
            max_tokens=6000,
            temperature=0.1,
            timeout=180,
            retries=2,
        )
        if synthesis_raw.startswith("```"):
            synthesis_raw = re.sub(r'^```\w*\s*', '', synthesis_raw)
            synthesis_raw = re.sub(r'\s*```\s*$', '', synthesis_raw)
        log(f"  Synthesis generated ({len(synthesis_raw)} chars)")
    except Exception as e:
        log(f"  Synthesis FAILED: {e}")
        synthesis_raw = json.dumps({"error": str(e)})

    # Step 15: Save
    log("  Step 15: Saving synthesis...")
    synthesis_file = output_file.replace(".jsonl", "_synthesis.json")
    try:
        with open(synthesis_file, "w") as f:
            f.write(synthesis_raw)
        log(f"  Saved to {synthesis_file}")
    except Exception as e:
        log(f"  Save FAILED: {e}")

    # Also save evidence
    evidence_file = output_file.replace(".jsonl", "_evidence.json")
    try:
        with open(evidence_file, "w") as f:
            json.dump({"ideas_count": len(all_ideas), "combo_evidence": combo_evidence}, f, indent=2, ensure_ascii=False)
        log(f"  Evidence saved to {evidence_file}")
    except Exception as e:
        log(f"  Evidence save FAILED: {e}")

    log("")
    log("=" * 60)
    log("SYNTHESIS COMPLETE")
    log(get_token_summary())
    log("=" * 60)


if __name__ == "__main__":
    main()
