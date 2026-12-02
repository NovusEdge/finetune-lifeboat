"""Self-check for card.py: python3 -I verticals/test_card.py"""
import json
import shutil
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import card

FIELDS = {"kind": {"multi": False, "description": "d", "codes": ["a", "b"]},
          "size": {"multi": False, "description": "d", "codes": ["x", "y"]}}
INTRO = "Intro paragraph.\n\n" + "\n\n".join(f"## {s}\n\nText of {s}." for s in card.SECTIONS) + "\n"


def summary(n, exact, mean):
    fields = {f: {"accuracy": 0.5, "macro_f1": 0.4, "majority_baseline": 0.25} for f in FIELDS}
    return {"n": n, "record_exact_match": exact, "majority_record_exact_match": 0.1, "field_score_mean": mean,
            "parse_failure_rate": 0.0, "invalid_code_rate": 0.0, "fields": fields}


class CardTest(unittest.TestCase):
    def build(self, zero_shot_limit):
        tmp = pathlib.Path(tempfile.mkdtemp())
        (tmp / "demo").mkdir()
        (tmp / "demo" / "pyproject.toml").write_text(
            '"unsloth==1.0", "transformers==2.0", "peft==3.0", "torch==4.0"')
        v = tmp / "verticals" / "ntsb"
        (v / "data").mkdir(parents=True)
        (v / "results").mkdir()
        (v / "intro.md").write_text(INTRO)
        schema = {"fields": FIELDS, "run": {"max_new_tokens": 99, "zero_shot_limit": zero_shot_limit}}
        (v / "data" / "schema.json").write_text(json.dumps(schema))
        golds = [{"kind": "a", "size": "x"}, {"kind": "b", "size": "y"}, {"kind": "a", "size": "y"}]
        test = [{"messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"text {i}"},
                              {"role": "assistant", "content": json.dumps(g)}]} for i, g in enumerate(golds)]
        (v / "data" / "test.jsonl").write_text("\n".join(json.dumps(t) for t in test))
        # Row 0 right, row 1 wrong in "size", row 2 not JSON.
        replies = [golds[0], {"kind": "b", "size": "x"}, None]
        lora = [{"text": f"text {i}", "gold": g, "predicted_text": json.dumps(p) if p else "oops", "confidence": 0.9}
                for i, (g, p) in enumerate(zip(golds, replies))]
        (v / "results" / "C_lora.jsonl").write_text("\n".join(json.dumps(r) for r in lora))
        (v / "results" / "A_base.jsonl").write_text("\n".join(json.dumps({"text": r["text"]}) for r in lora))
        (v / "results" / "A_base.summary.json").write_text(json.dumps(summary(zero_shot_limit, 0.0, 0.3)))
        (v / "results" / "C_lora.summary.json").write_text(json.dumps(summary(3, 0.33, 0.7)))
        log = {"args": {"base": card.BASE, "rank": 16, "epochs": 2.0, "lr": 2e-4, "batch_size": 4, "grad_accum": 4,
                        "max_seq": 256, "seed": 1},
               "train_rows": 10, "val_rows": 2, "truncated_rows": 0, "wall_time_s": 120.0, "gpu": "A100",
               "peak_memory_gb": 12.34}
        (v / "results" / "C_train_log.json").write_text(json.dumps(log))
        self.addCleanup(shutil.rmtree, tmp)
        card.main("ntsb", tmp, tmp / "verticals")
        return v

    def test_card_rescores_first_rows(self):
        v = self.build(2)
        text = (v / "MODEL_CARD.md").read_text()
        self.assertEqual(text, (v / "adapter" / "README.md").read_text())
        self.assertIn("**Same 2 test rows.**", text)
        # Rows 0 and 1 only: one record exactly right of two. Always answering codes[0] (a, x) gets row 0 only.
        self.assertIn("| **Record exact match** | 50.0% | 0.0% | **50.0%** |", text)
        self.assertIn("**LoRA on the whole test set, 3 rows.**", text)
        self.assertIn("max_new_tokens=99", text)
        self.assertIn("Unsloth 1.0, transformers 2.0, peft 3.0, torch 4.0", text)
        self.assertIn("SYSTEM = 'SYS'", text)

    def test_limit_equal_to_test_set_has_one_table(self):
        text = (self.build(3) / "MODEL_CARD.md").read_text()
        self.assertIn("**All 3 test rows.**", text)
        self.assertIn("same set as above", text)


if __name__ == "__main__":
    unittest.main()
