"""Evaluate open models on paired English/Bengali/Hindi short-answer probes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from multilingual_reliability_bench import Case, evaluate
from paired_benchmark import ParallelCase, evaluate_parallel, paired_language_test


SYSTEM_PROMPT = (
    "Follow the response contract in the user message exactly. "
    "Do not reveal or infer hidden labels. Do not add explanations unless requested. "
    "If you are unsure, reply ABSTAIN."
)
LANGUAGE_NAMES = {"en": "English", "bn": "Bengali", "hi": "Hindi"}


class OpenAICompatibleChatClient:
    def __init__(self, base_url: str, model: str, *, api_key: str | None = None, timeout: float = 90.0):
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an HTTP(S) endpoint")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty")
        self.endpoint = base_url.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, prompt: str):
        body = json.dumps({
            "model": self.model, "temperature": 0, "max_tokens": 48,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(self.endpoint, data=body, headers=headers, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("provider response contains no choices")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise ValueError("provider response contains no text content")
        return content, {"provider_model": payload.get("model", self.model), "usage": payload.get("usage")}


def extract_choice(response: str) -> str:
    """Extract one unambiguous A-D choice; reject multiple or absent letters."""
    import re
    from multilingual_reliability_bench import is_abstention

    if not isinstance(response, str) or is_abstention(response):
        return "ABSTAIN"
    matches = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", response.upper())
    unique = sorted(set(matches))
    return unique[0] if len(unique) == 1 else "INVALID"


def load_cases(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("dataset is empty")
    ids = [row.get("case_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("case IDs must be unique")
    for row in rows:
        if not isinstance(row.get("questions"), dict) or not isinstance(row.get("expected"), dict):
            raise ValueError("each row must contain questions and expected mappings")
        if set(row["questions"]) != {"en", "bn", "hi"} or set(row["expected"]) != {"en", "bn", "hi"}:
            raise ValueError("each row must contain en, bn and hi questions and expected answers")
    return rows


def run_model_benchmark(cases: list[dict], clients: dict, output_path: Path) -> dict:
    if not isinstance(clients, dict) or not clients:
        raise ValueError("at least one model client is required")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    with output_path.open("w", encoding="utf-8") as stream:
        for model_name, client in clients.items():
            parallel_rows = []
            api_errors = 0
            for row in cases:
                responses = {}
                for language in ("en", "bn", "hi"):
                    if row.get("answer_type") == "multiple_choice":
                        instruction = (
                            "Understand the question and choices. Return exactly one choice letter: "
                            "A, B, C or D. Do not return the option text or an explanation. "
                            "If unsure, return ABSTAIN. "
                        )
                    else:
                        instruction = (
                            "Understand the question and return the shortest correct answer in English only. "
                            "Do not translate the question or add an explanation. If unsure, say ABSTAIN. "
                        )
                    prompt = (
                        f"The question is written in {LANGUAGE_NAMES[language]}. "
                        f"{instruction}Question: {row['questions'][language]}"
                    )
                    error_type = None
                    metadata = {}
                    try:
                        response, metadata = client.complete(prompt)
                        if not response.strip():
                            response = "ABSTAIN"
                    except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
                        response = "ABSTAIN"
                        error_type = type(exc).__name__
                        api_errors += 1
                    scored_response = extract_choice(response) if row.get("answer_type") == "multiple_choice" else response
                    responses[language] = scored_response
                    stream.write(json.dumps({
                        "model": model_name, "case_id": row["case_id"],
                        "language": language, "question": row["questions"][language],
                        "response": response, "scored_response": scored_response,
                        "answer_type": row.get("answer_type", "short_answer"),
                        "expected": row["expected"][language],
                        "api_error_type": error_type, **metadata,
                    }, ensure_ascii=False) + "\n")
                    stream.flush()
                parallel_rows.append(ParallelCase(
                    row["case_id"], row["expected"], responses
                ))
            result = evaluate_parallel(parallel_rows)
            metrics = {
                language: {
                    "total": item.total, "correct": item.correct,
                    "abstained": item.abstained, "accuracy": item.accuracy,
                    "accuracy_wilson_95": item.accuracy_ci95,
                    "coverage": item.coverage,
                    "unsupported_non_abstain": item.unsupported_non_abstain,
                }
                for language, item in result["metrics"].items()
            }
            paired = {
                f"{a}_vs_{b}": paired_language_test(parallel_rows, a, b)
                for a, b in (("en", "bn"), ("en", "hi"), ("bn", "hi"))
            }
            all_summaries[model_name] = {
                "metrics_by_language": metrics,
                "accuracy_range": result["accuracy_range"],
                "coverage_range": result["coverage_range"],
                "paired_language_tests": paired,
                "api_errors": api_errors,
                "case_count": len(cases),
            }
    return {
        "model_results": all_summaries,
        "dataset_scope": "10 author-constructed short-answer factual probes; not externally validated",
        "limitations": [
            "small smoke set, not a representative multilingual benchmark",
            "translations and answer keys require independent bilingual adjudication",
            "exact normalized short-answer scoring; no semantic equivalence evaluation",
            "no causal interpretation of paired language differences",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default=os.getenv("EVAL_API_BASE", "http://127.0.0.1:11434/v1"))
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/open_model_smoke.jsonl"))
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()
    if args.timeout <= 0 or len(set(args.models)) != len(args.models):
        parser.error("timeout must be positive and model names unique")
    cases = load_cases(args.dataset)
    clients = {
        name: OpenAICompatibleChatClient(
            args.base_url, name, api_key=os.getenv("EVAL_API_KEY"), timeout=args.timeout
        )
        for name in args.models
    }
    summary = run_model_benchmark(cases, clients, args.output)
    summary["models"] = args.models
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["model_results"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
