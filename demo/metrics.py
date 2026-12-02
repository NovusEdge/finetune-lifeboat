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


def parse_record(text):
    """The JSON object in a reply, ignoring a code fence before it and any text after it; None when there is no valid object."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        rec, _ = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        return None
    return rec if isinstance(rec, dict) else None


def token_batches(lengths, budget, cap):
    """Index lists, longest prompt first. A batch grows while len * its longest prompt <= budget and len <= cap;
    a prompt over the budget runs alone."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches = []
    for i in order:
        if batches and len(batches[-1]) < cap and (len(batches[-1]) + 1) * lengths[batches[-1][0]] <= budget:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def _code(v, spec=None):
    """Comparison key of a code. A "leading_code" field compares only the first whitespace-separated token."""
    s = str(v).strip().casefold()
    if spec and spec.get("match") == "leading_code":
        s = s.split(None, 1)[0] if s else s
    return s


def _single(v, spec):
    return None if v is None else _code(v, spec)


def score_json(texts, gold, outs, schema):
    """Per-example records and summary metrics for replies that should be one JSON record.

    Codes compare case-insensitively (a field with "match": "leading_code" compares only its first token). A
    single-valued field scores accuracy and macro-F1 over the codes present in gold; a null or missing value is no
    prediction. A multi-valued field scores micro precision, recall and F1 over its code sets, and the share of
    rows whose set matches exactly. A reply that does not parse counts as an empty record. majority_baseline is
    the score of always answering codes[0], the train-majority code."""
    fields = schema["fields"]
    valid = {f: {_code(c, spec) for c in spec["codes"]} for f, spec in fields.items()}
    golds = [json.loads(g) for g in gold]
    preds = [parse_record(t) for t, _ in outs]
    records, per_field = [], {f: [] for f in fields}
    n_values = n_invalid = 0
    for x, g, (raw, conf), p in zip(texts, golds, outs, preds):
        got = p or {}
        field_ok = {}
        for f, spec in fields.items():
            if spec["multi"]:
                gv = {_code(v, spec) for v in g.get(f, [])}
                pv = {_code(v, spec) for v in (got.get(f) or [])}
                n_values += len(pv)
                n_invalid += len(pv - valid[f])
                field_ok[f] = gv == pv
            else:
                gv, pv = _code(g.get(f, ""), spec), _single(got.get(f), spec)
                if pv is not None:
                    n_values += 1
                    n_invalid += pv not in valid[f]
                field_ok[f] = gv == pv
            per_field[f].append((gv, pv))
        records.append({"text": x, "gold": g, "predicted_text": raw, "prediction": p,
                        "field_correct": field_ok, "record_correct": all(field_ok.values()), "confidence": conf})

    summary_fields, majority_ok = {}, [True] * len(records)
    for f, spec in fields.items():
        pairs = per_field[f]
        top = _code(spec["codes"][0], spec)
        if spec["multi"]:
            tp = sum(len(gv & pv) for gv, pv in pairs)
            fp = sum(len(pv - gv) for gv, pv in pairs)
            fn = sum(len(gv - pv) for gv, pv in pairs)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            hits = [gv == {top} for gv, _ in pairs]
            summary_fields[f] = {"precision": prec, "recall": rec,
                                 "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                                 "exact_set": sum(gv == pv for gv, pv in pairs) / len(pairs),
                                 "majority_baseline": sum(hits) / len(hits)}
        else:
            gv, pv = [g for g, _ in pairs], [p for _, p in pairs]
            hits = [g == top for g in gv]
            summary_fields[f] = {"accuracy": accuracy(gv, pv), "macro_f1": macro_f1(gv, pv, sorted(set(gv))),
                                 "majority_baseline": sum(hits) / len(hits)}
        majority_ok = [ok and h for ok, h in zip(majority_ok, hits)]
    headline = [s.get("accuracy", s.get("f1")) for s in summary_fields.values()]
    summary = {"record_exact_match": sum(r["record_correct"] for r in records) / len(records),
               "majority_record_exact_match": sum(majority_ok) / len(majority_ok),
               "field_score_mean": sum(headline) / len(headline),
               "parse_failure_rate": sum(p is None for p in preds) / len(preds),
               "invalid_code_rate": n_invalid / n_values if n_values else 0.0,
               "ece_10_bins": ece([r["confidence"] for r in records], [r["record_correct"] for r in records]),
               "fields": summary_fields}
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
