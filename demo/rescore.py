"""Rescore results/<run>.jsonl files from their stored model outputs, without a GPU. Speed fields are kept."""
import argparse
import json
import pathlib

import metrics

ap = argparse.ArgumentParser()
ap.add_argument("paths", nargs="+", type=pathlib.Path)
ap.add_argument("--labels", default=str(pathlib.Path(__file__).parent / "data" / "labels.json"))
ap.add_argument("--schema", help="schema.json of a JSON-record job; scores with score_json instead of the labels")
args = ap.parse_args()

schema = json.loads(pathlib.Path(args.schema).read_text()) if args.schema else None
labels = None if schema else json.loads(pathlib.Path(args.labels).read_text())
for path in args.paths:
    old = metrics.read_jsonl(path)
    outs = [(r["predicted_text"], r["confidence"]) for r in old]
    texts = [r["text"] for r in old]
    if schema:
        # score_json stores gold as a dict but reads it as a JSON string.
        records, scores = metrics.score_json(texts, [json.dumps(r["gold"]) for r in old], outs, schema)
    else:
        records, scores = metrics.score(texts, [r["gold"] for r in old], outs, labels)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = path.with_suffix(".summary.json")
    summary.write_text(json.dumps({**json.loads(summary.read_text()), **scores}, indent=1))
    print(path.stem, {k: round(v, 4) for k, v in scores.items() if not isinstance(v, dict)})
