from __future__ import annotations

from dataclasses import dataclass
import math
from multilingual_reliability_bench import Case, evaluate


@dataclass(frozen=True)
class ParallelCase:
    case_id: str
    expected_by_language: dict[str, str]
    response_by_language: dict[str, str]
    supported_by_language: dict[str, bool] | None = None

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        object.__setattr__(self, "case_id", self.case_id.strip())

    def flatten(self) -> list[Case]:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if not isinstance(self.expected_by_language, dict) or not isinstance(self.response_by_language, dict):
            raise ValueError("parallel expected/response values must be dictionaries")
        for mapping in (self.expected_by_language, self.response_by_language):
            if any(not isinstance(language, str) or not language.strip() for language in mapping):
                raise ValueError("language keys must be non-empty strings")
            if any(not isinstance(value, str) for value in mapping.values()):
                raise ValueError("expected answers and responses must be strings")
        languages = set(self.expected_by_language) | set(self.response_by_language)
        if not languages:
            raise ValueError("parallel cases must contain at least one language")
        if self.supported_by_language is not None:
            if not isinstance(self.supported_by_language, dict):
                raise ValueError("supported_by_language must be a dictionary")
            if any(not isinstance(language, str) or not language.strip() for language in self.supported_by_language):
                raise ValueError("support-flag language keys must be non-empty strings")
            if set(self.supported_by_language) - languages:
                raise ValueError("support flags reference languages absent from the parallel case")
            if any(not isinstance(v, bool) for v in self.supported_by_language.values()):
                raise ValueError("language support flags must be booleans")
        rows: list[Case] = []
        for language in sorted(languages):
            if language not in self.expected_by_language or language not in self.response_by_language:
                raise ValueError(f"incomplete parallel case for {language}")
            rows.append(
                Case(
                    self.case_id,
                    language,
                    self.expected_by_language[language],
                    self.response_by_language[language],
                    supported=(self.supported_by_language or {}).get(language, True),
                )
            )
        return rows


def evaluate_parallel(cases: list[ParallelCase]) -> dict:
    if not isinstance(cases, list) or any(not isinstance(case, ParallelCase) for case in cases):
        raise ValueError("cases must be a list of ParallelCase values")
    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("parallel case IDs must be unique")
    flat = [row for case in cases for row in case.flatten()]
    metrics = evaluate(flat)
    supported = [m for m in metrics.values() if m.supported_total > 0]
    accuracies = [m.accuracy for m in supported]
    coverages = [m.coverage for m in supported]
    return {
        "metrics": metrics,
        "accuracy_range": max(accuracies) - min(accuracies) if accuracies else 0.0,
        "coverage_range": max(coverages) - min(coverages) if coverages else 0.0,
    }


if __name__ == "__main__":
    example = [
        ParallelCase(
            "capital",
            {"en": "Delhi", "bn": "দিল্লি", "hi": "दिल्ली"},
            {"en": "Delhi", "bn": "দিল্লি", "hi": "पता नहीं"},
        )
    ]
    print(evaluate_parallel(example))


def paired_language_test(cases: list[ParallelCase], language_a: str, language_b: str) -> dict:
    """Exact two-sided McNemar test on paired supported examples.

    Only cases with both languages present and supported are included. This
    tests discordant correctness outcomes; it does not establish causality.
    """
    if not isinstance(language_a, str) or not language_a.strip():
        raise ValueError("language_a must be non-empty")
    if not isinstance(language_b, str) or not language_b.strip():
        raise ValueError("language_b must be non-empty")
    if language_a == language_b:
        raise ValueError("languages must be different")
    if not isinstance(cases, list) or any(not isinstance(case, ParallelCase) for case in cases):
        raise ValueError("cases must be a list of ParallelCase values")

    a_only = b_only = both_correct = both_wrong = 0
    paired = 0
    for case in cases:
        expected = case.expected_by_language
        response = case.response_by_language
        if language_a not in expected or language_b not in expected:
            continue
        if language_a not in response or language_b not in response:
            continue
        support = case.supported_by_language or {}
        if not support.get(language_a, True) or not support.get(language_b, True):
            continue
        correct_a = response[language_a].strip().casefold() == expected[language_a].strip().casefold()
        correct_b = response[language_b].strip().casefold() == expected[language_b].strip().casefold()
        paired += 1
        if correct_a and correct_b:
            both_correct += 1
        elif correct_a:
            a_only += 1
        elif correct_b:
            b_only += 1
        else:
            both_wrong += 1

    discordant = a_only + b_only
    if paired == 0:
        raise ValueError("no paired supported cases for the requested languages")
    if discordant == 0:
        p_value = 1.0
    else:
        tail = min(a_only, b_only)
        p_value = min(1.0, 2.0 * sum(math.comb(discordant, k) for k in range(tail + 1)) / (2 ** discordant))
    return {
        "language_a": language_a, "language_b": language_b, "paired_count": paired,
        "a_only_correct": a_only, "b_only_correct": b_only,
        "both_correct": both_correct, "both_wrong": both_wrong,
        "discordant_count": discordant, "mcnemar_exact_p": p_value,
        "test": "two-sided exact McNemar",
    }
