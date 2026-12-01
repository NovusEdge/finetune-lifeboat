import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import metrics


class MetricsTest(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(metrics.normalise("  `Card Arrival`.\nextra"), "card_arrival")
        self.assertEqual(metrics.normalise("card-arrival"), "card_arrival")
        self.assertEqual(metrics.normalise(""), "")

    def test_accuracy_and_f1(self):
        gold, pred = ["a", "a", "b", "b"], ["a", "b", "b", "zzz"]
        self.assertEqual(metrics.accuracy(gold, pred), 0.5)
        # a: tp1 fp0 fn1 -> 2/3 ; b: tp1 fp1 fn1 -> 1/2
        self.assertAlmostEqual(metrics.macro_f1(gold, pred, ["a", "b"]), (2 / 3 + 1 / 2) / 2)

    def test_ece(self):
        self.assertAlmostEqual(metrics.ece([1.0, 1.0], [1, 1]), 0.0)
        self.assertAlmostEqual(metrics.ece([0.9, 0.9], [1, 0]), 0.4)
        self.assertAlmostEqual(metrics.ece([0.0, 0.05], [0, 0]), 0.025)

    def test_to_label_keeps_label_case(self):
        labels = ["Refund_not_showing_up", "card_arrival"]
        self.assertEqual(metrics.to_label("Refund_not_showing_up", labels), "Refund_not_showing_up")
        self.assertEqual(metrics.to_label("refund not showing up", labels), "Refund_not_showing_up")
        self.assertEqual(metrics.to_label("made_up", labels), "made_up")
        _, s = metrics.score(["a", "b"], labels, [("Refund_not_showing_up", 0.9), ("nope", 0.5)], labels)
        self.assertEqual((s["accuracy"], s["invalid_label_rate"]), (0.5, 0.5))

    def test_label_trie(self):
        trie = metrics.label_trie([[1, 2], [1, 2, 3], [4]], end_id=0)
        self.assertEqual(trie[()], [1, 4])
        self.assertEqual(trie[(1, 2)], [0, 3])  # a label that prefixes another can still end
        self.assertEqual(trie[(4,)], [0])
        self.assertNotIn((1, 2, 3, 0), trie)

    def test_join_pool(self):
        sysm = {"role": "system", "content": "s"}
        prompts = [{"messages": [sysm, {"role": "user", "content": "hi"}]}]
        rows = metrics.join_pool(prompts, [{"text": "hi", "label": "greet"}])
        self.assertEqual(rows[0]["messages"][-1], {"role": "assistant", "content": "greet"})
        with self.assertRaises(AssertionError):
            metrics.join_pool(prompts, [{"text": "other", "label": "greet"}])

    def test_load_chat_joins_sibling_labels(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            p = {"messages": [{"role": "user", "content": "hi"}]}
            (d / "pool.jsonl").write_text(json.dumps(p) + "\n")
            (d / "pool_labels.jsonl").write_text(json.dumps({"text": "hi", "label": "greet"}) + "\n")
            self.assertEqual(metrics.load_chat(d / "pool.jsonl")[0]["messages"][-1]["content"], "greet")


if __name__ == "__main__":
    unittest.main()
