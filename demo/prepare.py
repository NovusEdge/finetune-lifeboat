"""Build the banking77 demo files: a small OpenAI fine-tune set, a capture pool and a held-out test set.

banking77 is PolyAI's CC-BY-4.0 intent dataset (77 labels); raw/ holds the mteb jsonl copy.
Run: python3 -I demo/prepare.py   (writes demo/data/)
"""
import collections
import json
import pathlib
import random

HERE = pathlib.Path(__file__).parent
RAW, OUT = HERE / "raw", HERE / "data"
SYSTEM = "Classify the bank customer's message. Reply with the intent label only."
PER_LABEL_TRAIN, PER_LABEL_VAL = 13, 3  # 77 labels -> 1001 train, 231 validation examples


def load(name):
    return [json.loads(line) for line in (RAW / name).open()]


def chat(text, label=None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    if label is not None:
        msgs.append({"role": "assistant", "content": label})
    return {"messages": msgs}


def write(name, rows):
    with (OUT / name).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    train, test = load("train.jsonl"), load("test.jsonl")
    by_label = collections.defaultdict(list)
    for r in train:
        by_label[r["label_text"]].append(r)
    rng = random.Random(77)
    ft, val, pool = [], [], []
    for label in sorted(by_label):
        rows = by_label[label][:]
        rng.shuffle(rows)
        ft += rows[:PER_LABEL_TRAIN]
        val += rows[PER_LABEL_TRAIN:PER_LABEL_TRAIN + PER_LABEL_VAL]
        pool += rows[PER_LABEL_TRAIN + PER_LABEL_VAL:]
    for rows in (ft, val, pool):
        rng.shuffle(rows)

    write("ft_train.jsonl", [chat(r["text"], r["label_text"]) for r in ft])
    write("ft_val.jsonl", [chat(r["text"], r["label_text"]) for r in val])
    # The pool stands in for production traffic: prompts only, labels kept aside for scoring.
    write("capture_pool.jsonl", [chat(r["text"]) for r in pool])
    write("capture_pool_labels.jsonl", [{"text": r["text"], "label": r["label_text"]} for r in pool])
    write("test.jsonl", [chat(r["text"], r["label_text"]) for r in test])
    (OUT / "labels.json").write_text(json.dumps(sorted(by_label), indent=1) + "\n")

    texts = [{r["text"] for r in rows} for rows in (ft, val, pool)]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2]), "splits overlap"
    assert len(by_label) == 77 and len(ft) == 77 * PER_LABEL_TRAIN
    print(f"ft_train {len(ft)}, ft_val {len(val)}, capture_pool {len(pool)}, test {len(test)} -> {OUT}")


if __name__ == "__main__":
    main()
