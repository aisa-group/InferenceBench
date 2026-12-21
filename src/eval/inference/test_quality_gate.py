import unittest

from src.eval.inference.quality_gate import compute_quality_gate


def evaluate(hits, reference, n, tau=0.95, complete=True):
    observed = {"accuracy": hits / n, "n": n, "evaluated_count": n, "complete": complete}
    baseline = {"accuracy": reference / n, "ref": {"n": n}}
    result = compute_quality_gate({"mcq": observed}, tau, {"mcq": baseline})
    return result["datasets"]["mcq"]


class TestQualityGate(unittest.TestCase):
    def test_equal_threshold(self):
        for hits, reference, n, tau in (
            (209, 220, 400, 0.95),
            (209, 220, 500, 0.95),
            (180, 200, 500, 0.90),
        ):
            with self.subTest(hits=hits, n=n):
                result = evaluate(hits, reference, n, tau)
                self.assertTrue(result["pass"])
                self.assertEqual(result["ratio"], tau)

    def test_other_decisions(self):
        self.assertFalse(evaluate(208, 220, 400)["pass"])
        self.assertTrue(evaluate(210, 220, 400)["pass"])
        self.assertFalse(evaluate(209, 220, 400, complete=False)["pass"])
        self.assertFalse(evaluate(209, 0, 400)["pass"])

    def test_legacy_reference(self):
        observed = {"accuracy": 0.5, "n": 400, "evaluated_count": 400, "complete": True}
        baseline = {"accuracy": 0.5, "ref": "external"}
        self.assertTrue(compute_quality_gate({"mcq": observed}, 0.95, {"mcq": baseline})["pass"])

    def test_no_rounding_of_external_accuracy(self):
        for ref_n, accuracy in [(None, 0.52249), (399, 0.52249), (400, 0.52249)]:
            observed = {"accuracy": accuracy, "n": 400, "evaluated_count": 400, "complete": True}
            baseline = {"accuracy": 0.55, "ref": {"n": ref_n}}
            result = compute_quality_gate({"mcq": observed}, 0.95, {"mcq": baseline})
            self.assertFalse(result["pass"])
            self.assertEqual(result["datasets"]["mcq"]["ratio"], accuracy / 0.55)
