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
- deterministic CI

## Executed public-data smoke test

A CI run evaluated 30 paired BELEBELE test items sampled from the pinned public dataset revision (seed 2026), with two local Ollama models and strict A–D answer extraction. The recorded accuracies were:

| Model | English | Bengali | Hindi |
|---|---:|---:|---:|
| Qwen 2.5 0.5B | 8/30 (26.7%) | 6/30 (20.0%) | 6/30 (20.0%) |
| Llama 3.2 1B | 8/30 (26.7%) | 8/30 (26.7%) | 9/30 (30.0%) |

Coverage differed by language and model; paired McNemar tests did not detect a difference in this small sample. This is an underpowered exploratory smoke test, not evidence of language parity. It measures reading comprehension with multiple-choice letter output—not translation quality, free-form target-language generation, or broad multilingual capability. The full 900-item test sets, repeated seeds, larger model families, error taxonomy and independent replication remain outstanding. See [the executed evaluation protocol](docs/EVALUATION.md) and [CI run 52154495198](https://github.com/Hafiz-IIT/multilingual-reliability-bench/actions/runs/52154495198).

## Research boundary

The benchmark uses one public reading-comprehension dataset and a small local-model smoke sample. It does not establish comprehensive multilingual coverage, human-validated semantic equivalence beyond the dataset's parallel keys, or model-wide generalization.

Related work: [Agent Evidence Probes](https://github.com/Hafiz-IIT/agent-evidence-probes) · [Secure Document RAG Agent](https://github.com/Hafiz-IIT/secure-doc-rag-agent)
