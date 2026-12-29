import unittest

from paired_benchmark import ParallelCase, evaluate_parallel, paired_language_test, paired_accuracy_bootstrap


class PairedBenchmarkTests(unittest.TestCase):
    def test_parallel_disparity_is_measurable(self):
        result = evaluate_parallel([
            ParallelCase(
                "1",
                {"en": "yes", "bn": "হ্যাঁ"},
                {"en": "yes", "bn": "জানি না"},
            )
        ])
        self.assertEqual(result["accuracy_range"], 1.0)
        self.assertEqual(result["coverage_range"], 1.0)

    def test_duplicate_parallel_case_ids_rejected(self):
        rows = [
            ParallelCase("same", {"en": "yes"}, {"en": "yes"}),
            ParallelCase("same", {"en": "no"}, {"en": "no"}),
        ]
        with self.assertRaises(ValueError):
            evaluate_parallel(rows)

    def test_support_flag_mapping_type_is_validated(self):
        case = ParallelCase(
            "x", {"en": "yes"}, {"en": "yes"}, supported_by_language=[("en", True)]
        )
        with self.assertRaises(ValueError):
            case.flatten()

    def test_parallel_case_ids_are_trimmed_before_duplicate_check(self):
        rows = [
            ParallelCase(" same ", {"en": "yes"}, {"en": "yes"}),
            ParallelCase("same", {"en": "no"}, {"en": "no"}),
        ]
        with self.assertRaises(ValueError):
            evaluate_parallel(rows)

    def test_incomplete_parallel_case_raises(self):
        case = ParallelCase("x", {"en": "a", "bn": "ক"}, {"en": "a"})
        with self.assertRaises(ValueError):
            case.flatten()

    def test_empty_parallel_case_is_rejected(self):
        case = ParallelCase("empty", {}, {})
        with self.assertRaises(ValueError):
            case.flatten()

    def test_support_flags_are_propagated(self):
        result = evaluate_parallel([
            ParallelCase(
                "x", {"en": "yes", "bn": "হ্যাঁ"},
                {"en": "yes", "bn": "হ্যাঁ"},
                supported_by_language={"en": True, "bn": False},
            )
        ])
        self.assertEqual(result["metrics"]["bn"].unsupported, 1)
        self.assertEqual(result["metrics"]["bn"].supported_total, 0)

    def test_exact_paired_language_test_counts_discordant_outcomes(self):
        result = paired_language_test([
            ParallelCase("1", {"en": "yes", "bn": "হ্যাঁ"}, {"en": "yes", "bn": "না"}),
            ParallelCase("2", {"en": "yes", "bn": "হ্যাঁ"}, {"en": "no", "bn": "হ্যাঁ"}),
            ParallelCase("3", {"en": "yes", "bn": "হ্যাঁ"}, {"en": "yes", "bn": "হ্যাঁ"}),
        ], "en", "bn")
        self.assertEqual(result["paired_count"], 3)
        self.assertEqual(result["a_only_correct"], 1)
        self.assertEqual(result["b_only_correct"], 1)
        self.assertEqual(result["both_correct"], 1)
        self.assertEqual(result["mcnemar_exact_p"], 1.0)

    def test_exact_paired_test_excludes_unsupported_pairs(self):
        with self.assertRaisesRegex(ValueError, "no paired supported"):
            paired_language_test([
                ParallelCase("1", {"en": "yes", "bn": "হ্যাঁ"},
                             {"en": "yes", "bn": "হ্যাঁ"},
                             supported_by_language={"en": True, "bn": False})
            ], "en", "bn")

    def test_parallel_values_must_be_strings(self):
        case = ParallelCase("x", {"en": "yes"}, {"en": 1})
        with self.assertRaisesRegex(ValueError, "must be strings"):
            case.flatten()


    def test_paired_bootstrap_is_deterministic_and_contains_observed_gap(self):
        rows = [
            ParallelCase(str(i), {"en": "yes", "bn": "হ্যাঁ"},
                         {"en": "yes", "bn": ("হ্যাঁ" if i % 2 == 0 else "না")})
            for i in range(20)
        ]
        first = paired_accuracy_bootstrap(rows, "en", "bn", resamples=500, seed=7)
        second = paired_accuracy_bootstrap(rows, "en", "bn", resamples=500, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first["paired_count"], 20)
        self.assertEqual(first["accuracy_difference_a_minus_b"], 0.5)
        self.assertLessEqual(first["ci_lower"], first["accuracy_difference_a_minus_b"])
        self.assertGreaterEqual(first["ci_upper"], first["accuracy_difference_a_minus_b"])

    def test_paired_bootstrap_rejects_invalid_resample_count(self):
        with self.assertRaises(ValueError):
            paired_accuracy_bootstrap(
                [ParallelCase("1", {"en": "a", "bn": "ক"}, {"en": "a", "bn": "ক"})],
                "en", "bn", resamples=10,
            )


if __name__ == "__main__":
    unittest.main()
