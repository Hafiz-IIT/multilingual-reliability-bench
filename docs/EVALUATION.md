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


## Executed local-model smoke result (10 probes per language)

Workflow run `51774869425` completed with two local Ollama models and zero API errors. Strict normalized short-answer accuracy / coverage were:

| Model | English | Bengali | Hindi |
|---|---:|---:|---:|
| `qwen2.5:0.5b` | 2/10 (0.20) / 0.40 | 0/10 (0.00) / 0.00 | 0/10 (0.00) / 0.10 |
| `llama3.2:1b` | 4/10 (0.40) / 0.50 | 3/10 (0.30) / 0.40 | 1/10 (0.10) / 0.30 |

The paired exact McNemar p-values (English vs Bengali, English vs Hindi, Bengali vs Hindi) were respectively 0.50, 0.50, 1.00 for Qwen and 1.00, 0.25, 0.625 for Llama. With only ten author-constructed probes per language, these values are exploratory and underpowered. The task requires English output for every input language; failure to follow that output constraint is scored incorrect. The results therefore measure a combination of input-language understanding and strict output-format compliance. The probe translations and answer keys have not been independently bilingual-adjudicated. Do not generalize these results to overall Bengali/Hindi model capability.
