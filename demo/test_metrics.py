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

    def test_parse_record(self):
        self.assertEqual(metrics.parse_record('{"a": "x"}'), {"a": "x"})
        self.assertEqual(metrics.parse_record('```json\n{"a": ["x", "y"]}\n```'), {"a": ["x", "y"]})
        self.assertIsNone(metrics.parse_record("no record here"))
        self.assertIsNone(metrics.parse_record('{"a": '))
        self.assertIsNone(metrics.parse_record('["a"]'))

    def test_score_json(self):
        schema = {"fields": {"event": {"multi": False, "codes": ["Fall", "Struck"]},
                             "findings": {"multi": True, "codes": ["f1", "f2", "f3"]}}}
        gold = [json.dumps({"event": "Fall", "findings": ["f1", "f2"]}),
                json.dumps({"event": "Struck", "findings": ["f3"]}),
                json.dumps({"event": "Fall", "findings": ["f1"]})]
        outs = [('{"event": "fall", "findings": ["f2", "F1"]}', 0.9),  # exact, case and order ignored
                ('{"event": "Burn", "findings": ["f3", "f9"]}', 0.6),  # wrong event, one extra finding
                ("I cannot tell", 0.1)]                               # parse failure
        records, s = metrics.score_json(["x", "y", "z"], gold, outs, schema)
        self.assertAlmostEqual(s["parse_failure_rate"], 1 / 3)
        self.assertAlmostEqual(s["record_exact_match"], 1 / 3)
        self.assertAlmostEqual(s["fields"]["event"]["accuracy"], 1 / 3)
        f = s["fields"]["findings"]  # tp 3, fp 1 (f9), fn 1 (row z's f1)
        self.assertAlmostEqual(f["precision"], 3 / 4)
        self.assertAlmostEqual(f["recall"], 3 / 4)
        self.assertAlmostEqual(f["f1"], 3 / 4)
        self.assertAlmostEqual(f["exact_set"], 1 / 3)
        self.assertAlmostEqual(s["invalid_code_rate"], 2 / 6)  # Burn and f9 out of six predicted values
        self.assertEqual([r["record_correct"] for r in records], [True, False, False])
        self.assertIsNone(records[2]["prediction"])

    def test_parse_record_ignores_trailing_text(self):
        self.assertEqual(metrics.parse_record('{"a": "x"} Note: {see above}'), {"a": "x"})
        self.assertEqual(metrics.parse_record('Here: {"a": {"b": 1}}\n```'), {"a": {"b": 1}})

    def test_token_batches(self):
        # longest first; a batch holds while count * longest <= budget and count <= cap
        self.assertEqual(metrics.token_batches([10, 50, 20, 40], budget=100, cap=8), [[1, 3], [2, 0]])
        self.assertEqual(metrics.token_batches([10, 10, 10, 10], budget=1000, cap=3), [[0, 1, 2], [3]])
        # a prompt over the budget still runs, alone
        self.assertEqual(metrics.token_batches([500, 5, 5], budget=100, cap=8), [[0], [1, 2]])
        self.assertEqual(metrics.token_batches([], budget=100, cap=8), [])

    def test_score_json_null_is_no_prediction(self):
        schema = {"fields": {"inj": {"multi": False, "codes": ["Fatal", "none"]}}}
        gold = [json.dumps({"inj": "none"})] * 2
        outs = [('{"inj": null}', 0.5), ("{}", 0.5)]
        _, s = metrics.score_json(["a", "b"], gold, outs, schema)
        self.assertEqual(s["fields"]["inj"]["accuracy"], 0.0)
        self.assertEqual(s["invalid_code_rate"], 0.0)  # nothing predicted, so nothing invalid

    def test_score_json_leading_code(self):
        schema = {"fields": {"part": {"multi": False, "match": "leading_code",
                                      "codes": ["340 FINGER(S)/THUMB", "none", "Other"]}}}
        gold = [json.dumps({"part": "340 FINGER(S)/THUMB"}), json.dumps({"part": "none"})]
        outs = [('{"part": "340 finger"}', 0.9), ('{"part": "None"}', 0.9)]
        _, s = metrics.score_json(["a", "b"], gold, outs, schema)
        self.assertEqual(s["fields"]["part"]["accuracy"], 1.0)
        self.assertEqual(s["invalid_code_rate"], 0.0)
        _, s = metrics.score_json(["a"], gold[:1], [('{"part": "999 X"}', 0.9)], schema)
        self.assertEqual((s["fields"]["part"]["accuracy"], s["invalid_code_rate"]), (0.0, 1.0))

    def test_score_json_majority_baseline(self):
        schema = {"fields": {"event": {"multi": False, "codes": ["Fall", "Struck"]},
                             "findings": {"multi": True, "codes": ["f1", "f2"]}}}
        gold = [json.dumps(g) for g in [{"event": "Fall", "findings": ["f1"]},
                                        {"event": "Fall", "findings": ["f1", "f2"]},
                                        {"event": "Struck", "findings": ["f1"]},
                                        {"event": "Fall", "findings": ["f2"]}]]
        _, s = metrics.score_json(list("abcd"), gold, [("{}", 0.1)] * 4, schema)
        self.assertAlmostEqual(s["fields"]["event"]["majority_baseline"], 3 / 4)
        self.assertAlmostEqual(s["fields"]["findings"]["majority_baseline"], 2 / 4)
        self.assertAlmostEqual(s["majority_record_exact_match"], 1 / 4)

    def test_zero_shot_json_other_hint(self):
        from unittest import mock
        with mock.patch.dict(sys.modules, {"modeling": mock.MagicMock(), "torch": mock.MagicMock()}):
            import eval as ev
        schema = {"fields": {"a": {"multi": False, "codes": ["x", "Other"]}, "b": {"multi": False, "codes": ["y"]}}}
        system = ev.zero_shot_json([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], schema)[0]
        hint = 'Use "Other" when none of the listed codes fits.'
        self.assertEqual(system["content"].count(hint), 1)
        self.assertLess(system["content"].index(hint), system["content"].index('"b"'))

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
