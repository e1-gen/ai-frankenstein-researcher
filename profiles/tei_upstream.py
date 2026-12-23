"""Same-model HF TEI contribution research; separate from model-compression work."""
DOMAIN = 'tei_upstream_same_model'
OBJECTIVE = 'Find, implement and validate a focused improvement suitable for Hugging Face TEI upstream review.'
CONSTRAINTS = [
    'Freeze weights, tokenizer, prefixes, dimensions, dtype and request semantics between arms.',
    'No distillation, token removal, model replacement or quantization in this research track.',
    'Prioritize material whole-TEI gains and distinct mechanisms; do not spend the four-hour GPU budget polishing marginal effects.',
    'Screen compatibility, critique and removable-time ceiling first; drop low-headroom ideas promptly, and validate promising signals only.',
    'Do not count parameter sweeps, extra models or variations of one kernel as independent hypotheses.',
    'Use current upstream baseline; report model, GPU, input lengths, batching and concurrency.',
    'Separate kernel, backend, HTTP latency/throughput and application pipeline measurements.',
    'Preserve unsupported-device fallback and CPU builds; report numerical and performance regressions.',
    'Paper mechanisms are hypotheses until verified in code and matched experiments.',
    'Publication or PR submission is not performed by the research runner.',
]
RESEARCH_SEEDS = [
    'GPU segmented reduction variable length sequences mean pooling kernel fusion inference',
    'transformer inference redundant intermediate memory writes fused residual layer normalization',
    'CUDA graph dynamic batching variable length encoder inference launch overhead',
    'GPU inference device host synchronization tensor metadata memory allocation overhead',
]
