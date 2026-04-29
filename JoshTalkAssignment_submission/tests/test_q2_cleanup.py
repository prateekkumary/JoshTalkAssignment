from unittest import TestCase

from joshtalks_assignment.q2_cleanup import build_cleanup_records


class Q2CleanupTest(TestCase):
    def test_number_normalization_scores_against_normalized_reference(self) -> None:
        record = build_cleanup_records([("मेरे साथ एक बार हुआ", "मेरे साथ 1 बार हुआ")])[0]
        self.assertGreater(record.raw_wer, 0.0)
        self.assertEqual(record.number_norm_wer, 0.0)
        self.assertTrue(record.improved_by_number_norm)
