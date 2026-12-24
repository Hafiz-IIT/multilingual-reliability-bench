# Statistical reporting limits

The benchmark reports exact-match accuracy, abstention and coverage, with unsupported-language cases tracked separately. The optional Wilson 95% interval is a descriptive binomial interval over supported test cases.

- It assumes independent case-level outcomes; it is not cluster-adjusted for repeated prompts, parallel translations, shared templates, or multiple outputs from the same model run.
- For paired multilingual comparisons, preserve case pairing and prefer paired bootstrap or McNemar-style analysis rather than treating language samples as independent.
- The benchmark currently contains synthetic fixtures and normalization-based exact match. It does not establish semantic equivalence, native-speaker correctness, or real-model performance.
