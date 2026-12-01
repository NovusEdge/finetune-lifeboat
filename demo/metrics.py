"""Pure-Python helpers shared by train.py and eval.py (no third-party imports)."""
import json
import pathlib


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def join_pool(prompts, labels):
    """Attach the human gold label to each prompt-only capture-pool row."""
    assert len(prompts) == len(labels), "pool and labels differ in length"
    rows = []
    for p, g in zip(prompts, labels):
        user = p["messages"][-1]["content"]
        assert user == g["text"], f"pool/label order mismatch at {user!r}"
        rows.append({"messages": p["messages"] + [{"role": "assistant", "content": g["label"]}]})
    return rows


def load_chat(path):
    """Read a chat jsonl. A prompt-only file X.jsonl is joined with X_labels.jsonl."""
    path = pathlib.Path(path)
    rows = read_jsonl(path)
    if rows and rows[0]["messages"][-1]["role"] != "assistant":
        rows = join_pool(rows, read_jsonl(path.with_name(path.stem + "_labels.jsonl")))
    return rows


def normalise(text):
    t = text.strip().splitlines()[0] if text.strip() else ""
    t = t.strip().strip("`'\"*. ").lower()
    return t.replace(" ", "_").replace("-", "_")


def to_label(text, labels):
    """Normalised prediction mapped onto the label set ignoring case; BANKING77 has one capitalised label."""
    t = normalise(text)
    return {l.lower(): l for l in labels}.get(t, t)


def score(texts, gold, outs, labels):
    """Per-example records and summary metrics from (decoded text, confidence) pairs."""
    pred = [to_label(t, labels) for t, _ in outs]
    conf = [c for _, c in outs]
    correct = [p == g for p, g in zip(pred, gold)]
    records = [{"text": x, "gold": g, "predicted_text": raw, "prediction": p, "valid_label": p in labels,
                "correct": ok, "confidence": c}
               for x, g, (raw, c), p, ok in zip(texts, gold, outs, pred, correct)]
    summary = {"accuracy": accuracy(gold, pred), "macro_f1": macro_f1(gold, pred, labels),
               "invalid_label_rate": sum(p not in labels for p in pred) / len(pred), "ece_10_bins": ece(conf, correct)}
    return records, summary


def label_trie(label_ids, end_id):
    """Map each token prefix of a label to the sorted tokens allowed next; a whole label is followed by end_id."""
    allowed = {}
    for ids in label_ids:
        seq = list(ids) + [end_id]
        for i in range(len(seq)):
            allowed.setdefault(tuple(seq[:i]), set()).add(seq[i])
    return {k: sorted(v) for k, v in allowed.items()}


def accuracy(gold, pred):
    return sum(g == p for g, p in zip(gold, pred)) / len(gold)


def macro_f1(gold, pred, labels):
    """Mean F1 over `labels`; a prediction outside `labels` counts as a miss for its gold class only."""
    scores = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def ece(confidences, correct, bins=10):
    """Expected calibration error with equal-width confidence bins."""
    n = len(confidences)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            conf = sum(confidences[i] for i in idx) / len(idx)
            acc = sum(correct[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - conf)
    return total
