"""Aviation: NTSB accident narrative to defining event, phase, injury, damage, finding and purpose of flight.

Source: FuzzyLabs/ntsb-accident-extraction (CC0-1.0), built from NTSB's public avall.mdb. It ships its own
train/val/test split and has no dates, so the shipped split is kept.
Run: python3 -I verticals/ntsb/prepare.py   (writes verticals/ntsb/data/)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import common

URL = "https://huggingface.co/datasets/FuzzyLabs/ntsb-accident-extraction/resolve/main/raw.jsonl"
SYSTEM = "Code this NTSB aviation accident narrative. Reply with one JSON object and nothing else."
# Cuts 1,266 of 10,272 narratives. The tail is usually later factual sections (medical, tests and research,
# wreckage, weather), so some finding_* evidence is lost. It keeps rows under 2,560 tokens.
MAX_CHARS = 8000
FIELDS = ["defining_event", "defining_phase", "highest_injury", "damage", "finding_domain", "finding_what",
          "purpose_of_flight"]
DESCRIPTIONS = {
    "defining_event": "The occurrence NTSB marked as defining for the accident.",
    "defining_phase": "Phase of flight of the defining event.",
    "highest_injury": "Highest injury level on board.",
    "damage": "Damage to the aircraft.",
    "finding_domain": "Domain of the cause or factor finding.",
    "finding_what": "What the finding concerns.",
    "purpose_of_flight": "Purpose of the flight.",
}


def narrative(doc):
    # About 11% carry an FAA-publication appendix that adds length and no label signal.
    doc = doc.split("ADDITIONAL INFORMATION", 1)[0].strip()
    return doc if len(doc) <= MAX_CHARS else doc[:MAX_CHARS].rsplit(" ", 1)[0]


def row(r):
    f = r["fields"]
    defining = next(o for o in f["occurrences"] if o["defining"])
    finding = f.get("finding") or {}
    return {"text": narrative(r["document"]), "defining_event": defining["event"],
            "defining_phase": defining["phase"], "highest_injury": f.get("highest_injury") or "Unknown",
            "damage": f.get("damage") or "Unknown", "finding_domain": finding.get("domain") or "Not determined",
            "finding_what": finding.get("what") or "Not determined",
            "purpose_of_flight": f.get("purpose_of_flight") or "Unknown"}


def main():
    raw = common.download(URL, HERE / "raw" / "raw.jsonl")
    splits = {"train": [], "val": [], "test": []}
    for line in raw.open():
        r = json.loads(line)
        splits[r["split"]].append(row(r))
    codes = common.collapse_rare(splits, FIELDS)
    common.write_split(HERE / "data", SYSTEM, FIELDS, splits, codes, DESCRIPTIONS,
                       run={"max_seq": 2560, "max_new_tokens": 256, "epochs": 2, "batch_size": 4, "grad_accum": 4,
                            "zero_shot_max_new_tokens": 384, "zero_shot_limit": 600})


if __name__ == "__main__":
    main()
