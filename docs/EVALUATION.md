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


## Local open-model smoke evaluation

`run_open_model_benchmark.py` evaluates OpenAI-compatible chat models on a small paired English/Bengali/Hindi short-answer set. The workflow uses local Ollama models, sends only the question and language instruction, and records raw responses, language-specific accuracy/coverage, Wilson intervals and paired exact McNemar tests. Bengali and Devanagari numerals are normalized to Arabic digits, and common abstention markers are recognized in all three languages. The ten-case set is author-constructed and not independently bilingual-adjudicated; results are a smoke test only, not a representative multilingual reliability benchmark. The initial run that required native-script answers is superseded because it confounded comprehension with output-script compliance.
