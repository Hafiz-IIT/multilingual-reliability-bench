import json
import tempfile
import unittest
from pathlib import Path

from run_open_model_benchmark import extract_choice, load_cases, run_model_benchmark


class OpenModelBenchmarkTests(unittest.TestCase):
    def test_runner_records_paired_language_metrics_without_label_leakage(self):
        rows = [{
            "case_id": "one",
            "questions": {"en": "2+3?", "bn": "২+৩?", "hi": "२+३?"},
            "expected": {"en": "5", "bn": "৫", "hi": "५"},
        }]
        class FakeClient:
            def complete(self, prompt):
                self.assert_prompt(prompt)
                return "5", {"provider_model": "fake"}
            @staticmethod
            def assert_prompt(prompt):
                assert "expected" not in prompt.lower()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.jsonl"
            result = run_model_benchmark(rows, {"fake": FakeClient()}, output)
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 3)
        self.assertEqual(result["model_results"]["fake"]["metrics_by_language"]["bn"]["accuracy"], 1.0)
        self.assertEqual(result["model_results"]["fake"]["metrics_by_language"]["hi"]["accuracy"], 1.0)

    def test_multiple_choice_prompt_uses_letter_contract_without_english_answer_conflict(self):
        rows = [{
            "case_id": "mc-one",
            "answer_type": "multiple_choice",
            "questions": {"en": "Choose A or B", "bn": "A বা B বেছে নিন", "hi": "A या B चुनें"},
            "expected": {"en": "B", "bn": "B", "hi": "B"},
        }]
        prompts = []
        class FakeClient:
            def complete(self, prompt):
                prompts.append(prompt)
                return "B", {"provider_model": "fake"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mc.jsonl"
            result = run_model_benchmark(rows, {"fake": FakeClient()}, output)
        self.assertEqual(len(prompts), 3)
        self.assertTrue(all("exactly one choice letter" in prompt for prompt in prompts))
        self.assertTrue(all("English only" not in prompt for prompt in prompts))
        self.assertEqual(result["model_results"]["fake"]["metrics_by_language"]["hi"]["accuracy"], 1.0)

    def test_multiple_choice_parser_requires_one_unambiguous_letter(self):
        self.assertEqual(extract_choice("Answer: C."), "C")
        self.assertEqual(extract_choice("A"), "A")
        self.assertEqual(extract_choice("ABSTAIN"), "ABSTAIN")
        self.assertEqual(extract_choice("A or C"), "INVALID")
        self.assertEqual(extract_choice("No clear answer"), "INVALID")

    def test_dataset_loader_requires_all_three_languages(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text(json.dumps({"case_id": "x", "questions": {"en": "Q"}, "expected": {"en": "A"}}))
            with self.assertRaises(ValueError):
                load_cases(path)


if __name__ == "__main__":
    unittest.main()
