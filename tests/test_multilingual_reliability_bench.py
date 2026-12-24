import unittest

from multilingual_reliability_bench import Case, accuracy_gap, evaluate, normalize, wilson_interval


class MultilingualBenchTests(unittest.TestCase):
    def test_unicode_normalization(self):
        self.assertEqual(normalize("  দিল্লি! "), "দিল্লি")

    def test_metrics(self):
        cases = [
            Case("1", "en", "yes", "yes"),
            Case("2", "en", "no", "unknown"),
            Case("1", "bn", "হ্যাঁ", "হ্যাঁ"),
            Case("2", "bn", "না", "ভুল", supported=False),
        ]
        metrics = evaluate(cases)
        self.assertEqual(metrics["en"].correct, 1)
        self.assertEqual(metrics["en"].abstained, 1)
        self.assertEqual(metrics["bn"].unsupported, 1)
        self.assertEqual(metrics["bn"].supported_total, 1)
        self.assertEqual(metrics["bn"].accuracy, 1.0)
        self.assertEqual(metrics["bn"].unsupported_non_abstain, 1)

    def test_unsupported_correct_answer_does_not_inflate_supported_accuracy(self):
        cases = [
            Case("1", "bn", "হ্যাঁ", "ভুল", supported=True),
            Case("2", "bn", "না", "না", supported=False),
        ]
        metrics = evaluate(cases)["bn"]
        self.assertEqual(metrics.total, 2)
        self.assertEqual(metrics.supported_total, 1)
        self.assertEqual(metrics.correct, 0)
        self.assertEqual(metrics.accuracy, 0.0)
        self.assertEqual(metrics.unsupported_non_abstain, 1)

    def test_unsupported_only_accuracy_is_undefined(self):
        metric = evaluate([
            Case("1", "xx", "answer", "answer", supported=False)
        ])["xx"]
        self.assertIsNone(metric.accuracy)
        self.assertIsNone(metric.coverage)
        self.assertEqual(metric.unsupported_non_abstain, 1)

    def test_empty_gold_answer_is_rejected(self):
        for expected in ("", "   ", "---"):
            with self.subTest(expected=expected):
                with self.assertRaises(ValueError):
                    Case("1", "en", expected, expected)

    def test_case_id_and_language_are_canonicalized_before_duplicate_check(self):
        cases = [
            Case(" same ", "EN", "yes", "yes"),
            Case("same", "en", "no", "no"),
        ]
        with self.assertRaises(ValueError):
            evaluate(cases)

    def test_duplicate_case_language_pairs_rejected(self):
        cases = [Case("same", "en", "yes", "yes"), Case("same", "en", "no", "no")]
        with self.assertRaises(ValueError):
            evaluate(cases)

    def test_unsupported_only_language_excluded_from_gap(self):
        cases = [Case("1", "en", "yes", "yes"), Case("2", "xx", "yes", "no", supported=False)]
        self.assertEqual(accuracy_gap(evaluate(cases)), {})

    def test_wilson_interval_bounds_and_small_samples(self):
        lo, hi = wilson_interval(10, 10)
        self.assertLess(lo, 1.0)
        self.assertEqual(hi, 1.0)
        lo0, hi0 = wilson_interval(0, 10)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        self.assertIsNone(wilson_interval(0, 0))

    def test_wilson_rejects_invalid_counts(self):
        for args in ((-1, 5), (6, 5), (1, -1), (True, 2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                wilson_interval(*args)

    def test_accuracy_ci_is_separate_from_unsupported_rows(self):
        metric = evaluate([Case("1", "bn", "yes", "yes", supported=True), Case("2", "bn", "yes", "no", supported=False)])["bn"]
        self.assertEqual(metric.supported_total, 1)
        self.assertEqual(metric.correct, 1)
        self.assertEqual(metric.accuracy_ci95, wilson_interval(1, 1))

    def test_gap(self):
        cases = [
            Case("1", "en", "a", "a"),
            Case("1", "bn", "ক", "খ"),
        ]
        gaps = accuracy_gap(evaluate(cases))
        self.assertEqual(gaps["bn"], 1.0)


if __name__ == "__main__":
    unittest.main()
