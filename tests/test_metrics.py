import unittest


class MetricsTests(unittest.TestCase):
    def test_perfect_ranking_and_threshold_counts(self):
        from braid.metrics import classification_metrics
        result = classification_metrics([0, 0, 1, 1], [.1, .2, .3, .4], .25)
        self.assertEqual(result['auroc'], 1.0)
        self.assertEqual(result['average_precision'], 1.0)
        self.assertEqual((result['tp'], result['fp'], result['tn'], result['fn']), (2, 0, 2, 0))

    def test_ties_are_not_artificially_perfect(self):
        from braid.metrics import classification_metrics
        result = classification_metrics([0, 1, 0, 1], [1, 1, 1, 1], 1)
        self.assertEqual(result['auroc'], .5)
        self.assertEqual(result['average_precision'], .5)

    def test_single_class_and_nan_are_rejected(self):
        from braid.metrics import classification_metrics
        for labels, scores in [([1, 1], [1, 2]), ([0, 1], [0, float('nan')])]:
            with self.assertRaises(ValueError):
                classification_metrics(labels, scores, .5)
