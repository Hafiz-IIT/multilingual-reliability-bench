# Roadmap

## Completed
- [x] Paired English/Bengali/Hindi BELEBELE ingestion with pinned dataset revision
- [x] Full-corpus answer-key consistency validation before any deterministic sample is drawn
- [x] Deterministic 50-item-per-language sample
- [x] Local Ollama evaluation for Qwen 2.5 0.5B and Llama 3.2 1B
- [x] Per-language accuracy, coverage, Wilson intervals and paired exact McNemar diagnostics
- [x] Raw response capture, model/runtime metadata, deterministic ordering and regression tests
- [x] CI execution and archived outputs

## Remaining before a fellowship-grade empirical claim
1. Run the full 900-item BELEBELE evaluation per language; report exact denominators and failures.
2. Repeat with multiple independent sample seeds and apply a stated multiple-comparison correction.
3. Add bootstrap confidence intervals for paired language gaps, with resampling at the question-pair level.
4. Expand beyond reading comprehension to free-form target-language tasks and a second independently sourced dataset.
5. Obtain native-speaker review of translated/adapted prompts and error categories; retain reviewer protocol and disagreement records.
6. Run version-pinned external model/API evaluations with rate limits, cost caps and raw outputs preserved.

The current 50-item local-model study is a smoke evaluation, not evidence of multilingual parity or broad language capability. No translation-quality or production-reliability claim is made.
