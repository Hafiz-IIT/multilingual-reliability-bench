# Evaluation Protocol

## Primary research question
Do comparable tasks show systematic differences in correctness, unsupported answering, or abstention across languages?

## Metrics
- Accuracy by language
- Coverage by language
- Unsupported-answer rate
- Reference-language accuracy gap
- Reviewer agreement

## Falsification criteria
- Metrics change because normalization corrupts text.
- Parallel cases are not semantically equivalent.
- Unsupported answers are hidden by aggregate accuracy.

## Reproducibility
```bash
python -m unittest discover -s tests -v
```

## Open-model evaluation runner
`run_open_model_benchmark.py` is retained as a reusable local-model runner. It requires an externally supplied dataset via `--dataset`; no new synthetic parallel case bank is included. The dataset must contain semantically equivalent, independently bilingual-adjudicated cases with expected answers for English, Bengali and Hindi. The runner records raw responses, language-specific accuracy/coverage, Wilson intervals and paired exact McNemar tests. Bengali and Devanagari numeral normalization and common abstention markers are covered by unit tests.

The earlier ten-probe author-constructed smoke experiment is not treated as research evidence: its translations and answer keys were not independently adjudicated, and strict exact-match scoring conflated input comprehension with output-format compliance. Do not use its results to claim multilingual capability.


## Real public dataset: BELEBELE

The preferred external evaluation source is [BELEBELE](https://huggingface.co/datasets/facebook/belebele), a multilingual multiple-choice reading-comprehension benchmark. The runner downloads the pinned Hugging Face revision `dd9520af047cac89fd3b7f5d463f17144b1627a2` for `eng_Latn`, `ben_Beng` and `hin_Deva`, aligns items by source link and question number, verifies that the parallel answer keys agree, and samples reproducibly using a declared seed. It stores the raw source snapshot and SHA-256 hashes in the CI artifact rather than committing a new dataset bank. The dataset is distributed under CC-BY-SA-4.0; retain attribution and share-alike obligations when redistributing derived data.

`run_belebele_benchmark.py` asks local Ollama models to answer each passage/question in its original language and return one A-D option. It reports accuracy, coverage, Wilson intervals and paired McNemar comparisons. The initial CI run samples 30 aligned items from the public test set; this is a smoke evaluation, not a full benchmark. The full language test sets and independent replication remain required before broad claims.


## Executed BELEBELE public-data smoke (30 paired items)

CI run `51776903720` downloaded all 900 rows for each of `eng_Latn`, `ben_Beng` and `hin_Deva` from the pinned revision, verified aligned question IDs and answer keys, then sampled 30 paired items with seed 2026. Two local Ollama models were evaluated with strict A-D answer extraction:

| Model | English accuracy / coverage | Bengali accuracy / coverage | Hindi accuracy / coverage |
|---|---:|---:|---:|
| `qwen2.5:0.5b` | 8/30 (0.267) / 0.767 | 6/30 (0.200) / 1.000 | 6/30 (0.200) / 0.967 |
| `llama3.2:1b` | 8/30 (0.267) / 0.467 | 8/30 (0.267) / 0.933 | 9/30 (0.300) / 0.967 |

The exact paired McNemar tests did not detect language-pair differences in this small sample (Qwen p-values: 0.6875, 0.7266, 1.0000; Llama: 1.0000 for all three pairs). These are underpowered exploratory results, not evidence of parity. The models are small, only 30 of 900 items were sampled, and one decoding configuration was used. Full 900-item evaluation, larger model families, repeated seeds, error taxonomy and independent replication remain outstanding. The raw source snapshot, hashes, outputs and metrics are in the workflow artifact.


## Corrected-prompt BELEBELE evaluation (50 paired items per language)

CI run [52154495198](https://github.com/Hafiz-IIT/multilingual-reliability-bench/actions/runs/52154495198) downloaded the pinned BELEBELE revision `dd9520af047cac89fd3b7f5d463f17144b1627a`, verified 900 rows per language and aligned answer keys, then sampled 50 question IDs with seed 2026. Two local Ollama models were evaluated using an explicit instruction to return one A–D option.

| Model | English correct / coverage | Bengali correct / coverage | Hindi correct / coverage |
|---|---:|---:|---:|
| `qwen2.5:0.5b` | 20/50 (0.400) / 1.00 | 15/50 (0.300) / 1.00 | 17/50 (0.340) / 1.00 |
| `llama3.2:1b` | 0/50 (0.000) / 0.06 | 10/50 (0.200) / 0.90 | 3/50 (0.060) / 0.34 |

All unsupported-non-abstain counts and API errors were zero. Accuracy Wilson intervals are broad at this sample size. The paired exact McNemar tests (50 paired items) were unadjusted: Qwen p-values were 0.4583 (English/Bengali), 0.7111 (English/Hindi), 0.8318 (Bengali/Hindi); Llama p-values were 0.00195, 0.25 and 0.0391, respectively. These are exploratory, with no multiple-comparison correction. The Llama results show a pronounced coverage/abstention difference across languages; its low English coverage should not be interpreted as semantic correctness. Qwen answered all cases but had only 30–40% accuracy.

The test measures reading comprehension and answer-letter compliance, not translation, free-form generation or general multilingual capability. Full 900-item evaluation, repeated seeds, larger model families, error taxonomy and independent replication remain outstanding.


## Paired bootstrap interval for language accuracy gaps

`paired_accuracy_bootstrap` resamples aligned question IDs (the paired unit) with replacement and returns a deterministic percentile interval for accuracy(language A) minus accuracy(language B). The seed, number of resamples, confidence level and paired denominator are returned with the interval. Unsupported pairs are excluded from both languages. This interval is descriptive; it does not adjust for multiple language comparisons, correct for dataset-level dependence, or establish causal language effects. Use multiple-comparison correction and independent bilingual review when reporting a family of language-pair results.
