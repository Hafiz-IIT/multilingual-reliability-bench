# Status

## Implemented
- paired multilingual prompt-case schema with explicit supported/unsupported and expected-refusal labels
- exact-match scoring for supported answerable cases
- explicit abstention scoring for unsupported and refusal-required cases
- separate unsupported over-answer and unnecessary-abstention metrics
- per-language accuracy, coverage and Wilson intervals
- paired exact McNemar tests across aligned language items
- deterministic paired question-level bootstrap intervals for accuracy gaps
- pinned BELEBELE public dataset ingestion with answer-key consistency checks
- deterministic sampling, raw response capture and runtime metadata
- duplicate case-key validation and deterministic result ordering
- full aligned BELEBELE corpus answer-key agreement is validated before subset sampling, so smoke runs cannot hide disagreements in unselected rows
- regression tests + GitHub Actions CI

## Executed open-model evaluation
A corrected-prompt run sampled 50 aligned BELEBELE questions per language (English, Bengali, Hindi) from pinned revision `dd9520af...`, with two local Ollama models. Qwen 2.5 0.5B accuracy was 40%, 30%, 34% (English/Bengali/Hindi) with 100% coverage. Llama 3.2 1B accuracy was 0%, 20%, 6% with coverage 6%, 90%, 34%. Unsupported non-abstain outputs and API errors were zero. See [CI run 52154495198](https://github.com/Hafiz-IIT/multilingual-reliability-bench/actions/runs/52154495198).

## Evaluation boundary
This is a 50-item per-language reading-comprehension smoke sample, not a full 900-item evaluation. Exact-match scoring and heuristic abstention detection remain limited. Unadjusted paired McNemar tests are exploratory. The result does not establish language parity, translation quality, free-form generation or general multilingual capability.

## Not claimed
- measured Bengali/Hindi/English capability parity
- human-validated translation or semantic labels beyond BELEBELE alignment
- broad cultural or dialect coverage
- production model reliability
- causal explanation for cross-language performance gaps
