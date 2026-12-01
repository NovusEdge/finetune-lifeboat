"""Rescore results/<run>.jsonl files from their stored model outputs, without a GPU. Speed fields are kept."""
import json
import pathlib
import sys

import metrics

labels = json.loads((pathlib.Path(__file__).parent / "data" / "labels.json").read_text())
for path in map(pathlib.Path, sys.argv[1:]):
    old = metrics.read_jsonl(path)
    records, scores = metrics.score([r["text"] for r in old], [r["gold"] for r in old],
                                    [(r["predicted_text"], r["confidence"]) for r in old], labels)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = path.with_suffix(".summary.json")
    summary.write_text(json.dumps({**json.loads(summary.read_text()), **scores}, indent=1))
    print(path.stem, {k: round(v, 4) for k, v in scores.items()})
