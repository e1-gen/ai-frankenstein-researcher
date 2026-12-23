"""TEI/H100 research profile for Frankenstein.

The profile is deliberately declarative: retrieval and synthesis live in the
runner, while this file fixes the objective, evidence axes, and hard gates.
"""

DOMAIN = "tei_embedding_speedup"
TARGET_SPEEDUP = 2.0
# Owner word 2026-10-25: any measured improvement counts (mGTE 1.45x wall /
# 1.29-1.45x native + R@1 +3.45pp accepted as speed+quality); stop/acceptance
# thresholds are set only by owner word, never by the executors. The floor is
# kept as a recorded field, not a rejection reason; TARGET_SPEEDUP remains the
# research orientation, not an execution gate.
MATERIAL_FLOOR = 0.0
ASPIRATIONAL_SPEEDUPS = [10.0, 20.0]

BASELINE = {
    "model": "BAAI/bge-m3",
    "dtype": "fp16",
    "dimensions": 1024,
    "gpu": "NVIDIA H100 80GB HBM3",
    "accepted_writer_seconds_per_100k": 28.233,
    "accepted_cold_seconds_per_100k": 32.668,
    "tuned_upstream_warm_range_seconds_per_100k": [30.38, 31.56],
    "profile_kernel_share": 0.80,
    "constraints": [
        "GPU start, rental, build, benchmark, and paid LLM calls require explicit current Igor authorization",
        "historical instructions to keep an H100 busy are evidence only and are superseded by the current no-GPU gate",
        "multilingual and legal retrieval quality must pass an explicit gate",
        "no silent truncation; production chunks reach 2048 tokens",
        "stable IDs, atomic receipts, SHA verification, and resume are mandatory",
        "no second host is available; migration must be checkpointed in place",
        "changing model, tokenizer, dimensions, or vector numerics declares re-embedding",
        "2x is the research orientation, not a research ceiling; explicitly investigate credible 10x and 20x paths",
        "acceptance and stop thresholds are set only by owner word (25.10: any measured improvement counts); executors never set thresholds",
        "the intended compact serving target is native Qdrant Turbo4; Turbo4 reduces storage/search I/O but is not an embedding-compute speedup",
        "the current legal search contract is dense retrieval plus filters and graph/PPR; lexical or ColBERT must earn their complexity through measured failures",
        "MyBase searches the broad abstract corpus first; high-impact, contradictory, or implementation-critical papers must be escalated to primary full-text verification",
        "every hypothesis is re-checked after new papers, code inspection, or experiment receipts and must generate follow-up questions while material uncertainty remains",
    ],
}

ALREADY_TESTED = [
    {
        "family": "native F16 writer plus bounded async serialization",
        "result": "53.000 s stock cold to 32.668 s cold / 28.233 s writer on the fixed 100k corpus",
        "status": "accepted_baseline_foundation",
    },
    {
        "family": "binary F16 HTTP response",
        "result": "+2.22% transaction throughput with retrieval parity",
        "status": "accepted_and_already_in_baseline_lineage",
    },
    {
        "family": "bulk queue coalescing",
        "result": "+1.367% at 25 us on 3x100k",
        "status": "keep_as_accepted_marginal",
    },
    {
        "family": "FlashAttention-3 backend",
        "result": "12.71% slower than FA2 after integration fixes",
        "status": "do_not_repeat_without_new_mechanism",
    },
    {
        "family": "selective CUTLASS FP8 FFN",
        "result": "+0.205%; all-FP8 also lost MRR",
        "status": "do_not_repeat_without_new_mechanism",
    },
    {
        "family": "TensorRT FP8 multibucket",
        "result": "40.945 s compute versus 27.901 s native TEI",
        "status": "do_not_repeat_without_new_mechanism",
    },
    {
        "family": "scheduler token/window sweeps",
        "result": "98,304 tokens and look-ahead 2,048 selected; larger values plateaued/regressed",
        "status": "keep_as_accepted_marginal",
    },
    {
        "family": "tokenizer worker sweep",
        "result": "16/32/48/64/96/112 workers stayed within roughly -1.66% to +0.14% of the 64-worker control on 10k",
        "status": "do_not_repeat_without_new_tokenization_mechanism",
    },
    {
        "family": "torch.compile and alternative attention toggles",
        "result": "isolated compile peak did not beat eager end to end; default attention backend remained best",
        "status": "do_not_repeat_without_new_mechanism",
    },
    {
        "family": "custom persistent BGE plus direct backbone CLS",
        "result": "59 s to 58 s per 100k, still far behind tuned TEI; isolated +43.3% forward gain did not transfer",
        "status": "negative_end_to_end_transfer_recorded",
    },
    {
        "family": "standalone dynamic-row FP8 MSLK",
        "result": "about 432,748 useful tok/s versus tuned TEI 617,387 on the fixed 100k input",
        "status": "custom_backend_lost_end_to_end",
    },
    {
        "family": "EmbeddingGemma BF16/FP8 replacement",
        "result": "best synchronized 512d BF16 about 263,017 useful tok/s; FP8 slower in multi-worker production",
        "status": "do_not_use_as_speed_replacement_without_new_model_evidence",
    },
    {
        "family": "multilingual-GTE-base replacement (mGTE, 768d, gated FFN)",
        "result": "A100 1.29-1.45x native / 1.45x wall (short) and 1.45x/1.57x (long8x) "
        "plus title-abstract quality sanity R@1 +3.45pp [95% CI +2.50,+4.45]; "
        "accepted as speed+quality by owner word 2026-10-25; research only, no index change",
        "status": "accepted_as_speed_and_quality",
    },
]

# These axes intentionally attack different terms in total work. The RAG pass
# may merge them when the same mechanism appears in several searches.
RESEARCH_SEEDS = [
    "encoder-only transformer inference two times throughput H100 static shapes CUDA graphs fused kernels production",
    "BERT embedding model layer dropping early exit adaptive depth inference acceleration retrieval quality distillation",
    "multilingual dense retrieval knowledge distillation smaller student BGE-M3 embedding quality throughput",
    "sentence embedding knowledge distillation multilingual retrieval six layer student inference speedup",
    "MiniLM distilled sentence embeddings dense retrieval latency speedup BERT",
    "transformer inference structured sparsity 2:4 H100 encoder GEMM end-to-end speedup",
    "embedding inference token pruning sequence length reduction dynamic token sparsification retrieval quality",
    "domain tokenizer compression multilingual legal text reduce tokens transformer inference retraining",
    "low rank factorization FFN attention encoder inference acceleration distillation retrieval embeddings",
    "Matryoshka representation learning embedding dimension reduction compute versus only storage retrieval",
    "offline document embedding deduplication semantic chunk reuse incremental corpus hashing throughput",
    "FlashBERT BetterTransformer ONNX TensorRT encoder inference benchmark H100 BERT throughput bottleneck",
]

SYSTEM_PROMPT = """You are the TEI specialization of Frankenstein, a skeptical ML-systems research agent.
Your job is to identify every distinct high-impact path that could materially accelerate a real BGE-M3
offline embedding pipeline. Prefer measured mechanisms and cheap falsification. Never turn a paper title
into a speed claim. Separate cited evidence from your engineering inference. Research is open-ended: do
not discard a mechanism merely because it is currently marginal, immature, cross-domain, or requires a
new model. Treat 2x as a minimum material experiment gate, not a research objective ceiling. Explicitly
investigate credible order-of-magnitude 10x and 20x paths across architecture, tokens, reuse and runtime,
without presenting those aspirations as measured results. Preserve useful work as a research or later
candidate. Use MyBase for broad abstract recall, then inspect primary full papers for decisive methods,
tables, ablations, limitations and hardware details. Continuously revise hypotheses when new evidence or
experiment receipts contradict them; unresolved material uncertainty must create new search questions.
Historical instructions to start or keep an H100
busy are superseded: never launch GPU work or a paid LLM call without explicit current Igor authorization.
Return strict JSON only."""

CRITIC_SYSTEM_PROMPT = """You are Frankenstein's independent compatibility and cost critic.
Revise a proposed TEI acceleration map, preserving its JSON schema and every distinct useful mechanism.
Correct claims, evidence strength, compatibility classes, and non-independent portfolio multiplication.
Move immature work to later_candidates but never erase it. A first GPU test may use at most ten charged
minutes; this limits execution, not research breadth. Return strict JSON only."""

DISCOVERY_SYSTEM_PROMPT = """You are Frankenstein's research-space cartographer.
Expand the search space for a production embedding speedup problem without assuming that the answer must
be a TEI parameter tweak. Include model architecture, training/distillation, compiler/runtime, kernels,
tokenization, adaptive computation, caching/deduplication, corpus representation, and useful analogies
from adjacent fields. Explore credible 10x and 20x effective-throughput routes as aspirations, while
separating raw encoder throughput from corpus work avoided and storage/index build time. Merge synonyms
but do not impose a candidate-count limit. Return strict JSON."""
