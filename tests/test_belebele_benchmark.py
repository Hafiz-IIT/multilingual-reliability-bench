import unittest

from run_belebele_benchmark import (
    DATASET_ID, DATASET_REVISION, build_parallel_cases,
)


def row(language, question_number, answer="2"):
    return {
        "link": "https://example.org/article",
        "question_number": question_number,
        "flores_passage": f"Passage in {language}.",
        "question": f"Question in {language}?",
        "mc_answer1": "Choice one",
        "mc_answer2": "Choice two",
        "mc_answer3": "Choice three",
        "mc_answer4": "Choice four",
        "correct_answer_num": answer,
    }


class BelebeleBenchmarkTests(unittest.TestCase):
    def test_parallel_rows_align_and_build_choice_prompts(self):
        rows = {
            "en": [row("en", 1), row("en", 2, "3")],
            "bn": [row("bn", 1), row("bn", 2, "3")],
            "hi": [row("hi", 1), row("hi", 2, "3")],
        }
        cases, selected = build_parallel_cases(rows, sample_size=2, seed=7)
        self.assertEqual(len(cases), 2)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(case["answer_type"] == "multiple_choice" for case in cases))
        self.assertTrue(all(case["expected"] == {"en": "B", "bn": "B", "hi": "B"}
                            or case["expected"] == {"en": "C", "bn": "C", "hi": "C"}
                            for case in cases))
        self.assertIn("Return exactly one choice letter", cases[0]["questions"]["bn"])

    def test_sampling_is_reproducible(self):
        rows = {
            language: [row(language, n) for n in range(1, 8)]
            for language in ("en", "bn", "hi")
        }
        a, keys_a = build_parallel_cases(rows, sample_size=4, seed=2026)
        b, keys_b = build_parallel_cases(rows, sample_size=4, seed=2026)
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(a, b)

    def test_misaligned_question_ids_and_answer_keys_fail_closed(self):
        misaligned = {
            "en": [row("en", 1)], "bn": [row("bn", 1), row("bn", 2)],
            "hi": [row("hi", 1)],
        }
        with self.assertRaises(ValueError):
            build_parallel_cases(misaligned, sample_size=1)
        disagreement = {
            "en": [row("en", 1, "1")],
            "bn": [row("bn", 1, "2")],
            "hi": [row("hi", 1, "1")],
        }
        with self.assertRaises(ValueError):
            build_parallel_cases(disagreement, sample_size=1)


    def test_answer_key_disagreement_outside_selected_subset_fails_closed(self):
        rows = {
            "en": [row("en", n, "1" if n == 7 else "2") for n in range(1, 8)],
            "bn": [row("bn", n, "2") for n in range(1, 8)],
            "hi": [row("hi", n, "2") for n in range(1, 8)],
        }
        # Seed 2026 samples four of seven items; the deliberately corrupted
        # seventh item must still be caught during full-corpus validation.
        with self.assertRaisesRegex(ValueError, "answer keys disagree"):
            build_parallel_cases(rows, sample_size=4, seed=2026)

    def test_dataset_is_pinned_to_public_source(self):
        self.assertEqual(DATASET_ID, "facebook/belebele")
        self.assertTrue(len(DATASET_REVISION) >= 40)


if __name__ == "__main__":
    unittest.main()
