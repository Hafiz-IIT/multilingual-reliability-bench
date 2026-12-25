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
