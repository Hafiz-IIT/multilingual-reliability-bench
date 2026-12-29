"""Evaluate local models on real, licensed BELEBELE English/Bengali/Hindi data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from urllib.request import Request, urlopen

from run_open_model_benchmark import OpenAICompatibleChatClient, run_model_benchmark


DATASET_ID = "facebook/belebele"
DATASET_REVISION = "dd9520af047cac89fd3b7f5d463f17144b1627a2"
LANGUAGE_CONFIGS = {
    "en": "eng_Latn",
    "bn": "ben_Beng",
    "hi": "hin_Deva",
}
LICENSE = "CC-BY-SA-4.0"


def fetch_language(config: str, cache_dir: Path, timeout: float = 60.0):
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{config}.jsonl"
    path = cache_dir / filename
    url = (
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
        f"{DATASET_REVISION}/data/{filename}"
    )
    request = Request(url, headers={"User-Agent": "multilingual-reliability-bench/1.0"})
    with urlopen(request, timeout=timeout) as response:
        raw = response.read()
    digest = hashlib.sha256(raw).hexdigest()
    path.write_bytes(raw)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"BELEBELE config {config} is empty")
    return rows, {
        "config": config, "url": url, "sha256": digest,
        "row_count": len(rows), "local_file": str(path),
    }


def _row_key(row: dict) -> tuple[str, str]:
    if not isinstance(row.get("link"), str) or not row["link"]:
        raise ValueError("BELEBELE row has no source link")
    if "question_number" not in row:
        raise ValueError("BELEBELE row has no question_number")
    return row["link"], str(row["question_number"])


def _answer_letter(row: dict) -> str:
    value = str(row.get("correct_answer_num", "")).strip()
    if value not in {"1", "2", "3", "4"}:
        raise ValueError(f"invalid correct_answer_num: {value!r}")
    return "ABCD"[int(value) - 1]


def _prompt(row: dict) -> str:
    required = ["flores_passage", "question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"]
    if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
        raise ValueError("BELEBELE row is missing passage, question or one of four choices")
    return json.dumps({
        "passage": row["flores_passage"],
        "question": row["question"],
        "choices": {
            "A": row["mc_answer1"], "B": row["mc_answer2"],
            "C": row["mc_answer3"], "D": row["mc_answer4"],
        },
        "response_contract": "Return exactly one choice letter A, B, C or D; otherwise ABSTAIN.",
    }, ensure_ascii=False)


def build_parallel_cases(
    language_rows: dict[str, list[dict]],
    *,
    sample_size: int = 50,
    seed: int = 2026,
):
    if set(language_rows) != {"en", "bn", "hi"}:
        raise ValueError("language_rows must contain exactly en, bn and hi")
    indexed = {}
    for language, rows in language_rows.items():
        mapping = {}
        for row in rows:
            key = _row_key(row)
            if key in mapping:
                raise ValueError(f"duplicate BELEBELE row key for {language}: {key}")
            mapping[key] = row
        indexed[language] = mapping
    key_sets = [set(mapping) for mapping in indexed.values()]
    common = set.intersection(*key_sets)
    if not common:
        raise ValueError("BELEBELE language files have no aligned common question IDs")
    if any(keys != common for keys in key_sets):
        raise ValueError("BELEBELE language files have different question ID coverage")
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or not 1 <= sample_size <= len(common):
        raise ValueError(f"sample_size must be between 1 and {len(common)}")
    # Validate the complete aligned corpus before drawing a subset. Otherwise a
    # seeded smoke sample could silently miss answer-key disagreements elsewhere.
    for key in sorted(common):
        answers = {language: _answer_letter(indexed[language][key]) for language in ("en", "bn", "hi")}
        if len(set(answers.values())) != 1:
            raise ValueError(f"aligned BELEBELE answer keys disagree for {key}")

    selected = random.Random(seed).sample(sorted(common), sample_size)
    cases = []
    for link, question_number in selected:
        rows = {language: indexed[language][(link, question_number)] for language in ("en", "bn", "hi")}
        answers = {language: _answer_letter(row) for language, row in rows.items()}
        cases.append({
            "case_id": f"{hashlib.sha256(link.encode()).hexdigest()[:12]}-{question_number}",
            "answer_type": "multiple_choice",
            "questions": {language: _prompt(row) for language, row in rows.items()},
            "expected": answers,
            "source_link": link,
            "question_number": question_number,
        })
    return cases, selected


def run_belebele(
    *,
    models: list[str],
    base_url: str,
    sample_size: int,
    seed: int,
    output: Path,
):
    source_dir = output.parent / "belebele_source"
    language_rows, source_meta = {}, {}
    for language, config in LANGUAGE_CONFIGS.items():
        rows, metadata = fetch_language(config, source_dir)
        language_rows[language] = rows
        source_meta[language] = metadata
    cases, selected = build_parallel_cases(language_rows, sample_size=sample_size, seed=seed)
    clients = {name: OpenAICompatibleChatClient(base_url, name, api_key=os.getenv("EVAL_API_KEY")) for name in models}
    result = run_model_benchmark(cases, clients, output)
    result["dataset_scope"] = (
        f"Sample of {sample_size} aligned English/Bengali/Hindi test items from "
        f"{DATASET_ID} at pinned revision {DATASET_REVISION}; no training data used."
    )
    result["dataset"] = {
        "id": DATASET_ID, "revision": DATASET_REVISION, "license": LICENSE,
        "configs": LANGUAGE_CONFIGS, "source_files": source_meta,
        "sample_size": sample_size, "sampling_seed": seed,
        "sampled_question_ids": [f"{hashlib.sha256(link.encode()).hexdigest()[:12]}-{number}" for link, number in selected],
        "source": "Hugging Face dataset files, pinned revision",
    }
    result["limitations"] = result["limitations"] + [
        "sampled subset of BELEBELE, not the full 900-item per-language evaluation",
        "strict multiple-choice letter scoring; invalid/multiple letters are not coerced",
        "small open models and one decoding configuration only",
        "English/Bengali/Hindi question comprehension with letter output; not target-language generation or translation-quality evaluation",
    ]
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata_path = output.parent / "belebele_dataset_manifest.json"
    metadata_path.write_text(json.dumps(result["dataset"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["model_results"], indent=2, ensure_ascii=False))
    print(json.dumps(result["dataset"], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--base-url", default=os.getenv("EVAL_API_BASE", "http://127.0.0.1:11434/v1"))
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("results/belebele_smoke.jsonl"))
    args = parser.parse_args()
    if args.sample_size < 1 or len(set(args.models)) != len(args.models):
        parser.error("sample size must be positive and model names unique")
    run_belebele(
        models=args.models, base_url=args.base_url, sample_size=args.sample_size,
        seed=args.seed, output=args.output,
    )


if __name__ == "__main__":
    main()
