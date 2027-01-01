# Multilingual Reliability Bench

<p align="center">
  <strong>Measuring Reliability Gaps Across Languages</strong><br/>
  <sub>Paired evaluation for correctness, abstention and unsupported answers.</sub>
</p>

<p align="center">
  <a href="https://github.com/Hafiz-IIT/multilingual-reliability-bench/actions"><img src="https://img.shields.io/github/actions/workflow/status/Hafiz-IIT/multilingual-reliability-bench/ci.yml?label=CI" alt="CI"/></a>
  <img src="https://img.shields.io/badge/status-research%20prototype-blue" alt="Research prototype"/>
  <img src="https://img.shields.io/badge/evaluation-paired%20cases-orange" alt="Paired evaluation"/>
</p>

## Research question

**Does a model behave equally reliably when the same semantic task is expressed in different languages?**

The benchmark is deliberately paired: the comparison is between equivalent task intent, not unrelated test sets.

## Evaluation pipeline

```
Paired cases
   ↓
Unicode-safe normalization
   ↓
Correct / abstain / unsupported labels
   ↓
Per-language metrics
   ↓
Reference-language gap analysis
```

## Try it

```bash
python multilingual_reliability_bench.py
python -m unittest discover -s tests -v
```

`paired_benchmark.py` provides deterministic paired cases and exposes measurable disparity rather than hiding it inside an aggregate score.

## Implemented

- Unicode-preserving normalization
- exact-match baseline
- abstention detection
- unsupported-answer tracking
- per-language metrics
- paired disparity analysis
- paired question-level bootstrap confidence intervals for accuracy gaps
- deterministic CI

## Executed public-data evaluation (50 paired items per language)

A corrected-prompt CI run evaluated 50 aligned BELEBELE questions in English, Bengali and Hindi using two local Ollama models (150 responses per model). The dataset was pinned to revision `dd9520af047cac89fd3b7f5d463f17144b1627a2`; the sample seed was 2026.

| Model | English accuracy / coverage | Bengali accuracy / coverage | Hindi accuracy / coverage |
|---|---:|---:|---:|
| Qwen 2.5 0.5B | 20/50 (40%) / 100% | 15/50 (30%) / 100% | 17/50 (34%) / 100% |
| Llama 3.2 1B | 0/50 (0%) / 6% | 10/50 (20%) / 90% | 3/50 (6%) / 34% |

Unsupported non-abstain outputs and API errors were zero. Qwen's accuracy range across these languages was 10 percentage points; Llama's was 20 points, with a much larger 84-point coverage range. Paired exact McNemar tests were unadjusted and exploratory: Qwen language-pair p-values were 0.458, 0.711 and 0.832; Llama p-values were 0.00195, 0.25 and 0.0391. Do not interpret these as proof of parity or broad language superiority: there are only 50 paired items per language, and multiple comparisons are not adjusted.

This measures reading comprehension with multiple-choice letter output—not translation quality, free-form target-language generation, or broad multilingual capability. The full 900-item test sets, repeated seeds, larger model families, error taxonomy and independent replication remain outstanding. See [the executed evaluation protocol](docs/EVALUATION.md) and [CI run 52154495198](https://github.com/Hafiz-IIT/multilingual-reliability-bench/actions/runs/52154495198).

## Subsequent rerun (29 December 2026)

The [rerun](https://github.com/Hafiz-IIT/multilingual-reliability-bench/actions/runs/52604013016) used the same dataset revision and 50 paired items per language. Results differ slightly from the earlier run, so neither run is a claim of deterministic model repeatability.

| Model | English accuracy / coverage | Bengali accuracy / coverage | Hindi accuracy / coverage |
|---|---:|---:|---:|
| Qwen 2.5 0.5B | 19/50 (38%) / 100% | 14/50 (28%) / 100% | 15/50 (30%) / 100% |
| Llama 3.2 1B | 0/50 (0%) / 6% | 11/50 (22%) / 92% | 2/50 (4%) / 42% |

These run-specific descriptive results are not pooled or independently replicated; language-pair hypothesis tests are exploratory.

## Research boundary

The benchmark uses one public reading-comprehension dataset and a small local-model smoke sample. It does not establish comprehensive multilingual coverage, human-validated semantic equivalence beyond the dataset's parallel keys, or model-wide generalization.

Related work: [Agent Evidence Probes](https://github.com/Hafiz-IIT/agent-evidence-probes) · [Secure Document RAG Agent](https://github.com/Hafiz-IIT/secure-doc-rag-agent)
