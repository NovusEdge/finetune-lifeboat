"""Safety: OSHA severe injury narrative to OIICS event, source, nature, body part and amputation.

Source: OSHA Severe Injury Reports, January2015toDecember2025.csv (Final Narrative is scrubbed of personal data by OSHA).
osha.gov blocks scripted downloads, so the zip is fetched by hand; this script never downloads.
Only 2024-2025 is used: OSHA moved from OIICS 2.01 to OIICS 3.0 on 1 Jan 2024 (fractures were 111, are now 124;
event, nature and part-of-body groups were renumbered, with no crosswalk in the file), so 2015-2023 labels are a
different code system from the 2024-2025 test labels. Split by event date inside that era: train 2024-01 to 2025-08,
validation 2025-09, test 2025-10 to 2025-12.
Run: python3 -I verticals/osha/prepare.py     (standard library only)
Writes verticals/osha/data/.
"""
import collections
import csv
import io
import json
import math
import pathlib
import random
import re
import sys
import zipfile

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import common

ZIP = HERE / "raw" / "osha.zip"
URL = "https://www.osha.gov/sites/default/files/January2015toDecember2025.zip"
MEMBER = "January2015toDecember2025.csv"
SYSTEM = "Code this OSHA severe injury report. Reply with one JSON object and nothing else."
# OIICS codes are hierarchical by digit, but the file carries titles only for the detail codes it uses, not for
# the parent groups ("64" has no row of its own), and a detail title is not a parent name. Truncated fields
# therefore carry the code alone. Codes shorter than the depth (e.g. "60", "6") stay as they are.
DEPTH = {"event": 3, "source": 2, "nature": 3, "part_of_body": 3}
COLUMNS = {"event": "Event", "source": "Source", "nature": "Nature", "part_of_body": "Part of Body"}
TITLES = {"event": "EventTitle", "source": "SourceTitle", "nature": "NatureTitle", "part_of_body": "Part of Body Title"}
DESCRIPTIONS = {
    "event": "OIICS 3.0 event or exposure group (3-digit code): how the injury happened.",
    "source": "OIICS 3.0 source group (2-digit code): the object, substance, surface or person that directly produced the injury.",
    "nature": "OIICS 3.0 nature of injury (3-digit code): the physical characteristic of the injury.",
    "part_of_body": "OIICS 3.0 part of body affected (3-digit code).",
    "amputation": "Whether the injury involved an amputation.",
}
FIELDS = [*COLUMNS, "amputation"]
OIICS3_START = (2024, 1)  # first event month coded with OIICS 3.0
VAL_START, TEST_START = (2025, 9), (2025, 10)
TRAIN_CAP, VAL_CAP, TEST_CAP = 30_000, 500, 2_000
INSTRUCTION_TOKENS = 80  # system prompt, chat template and field list


def record(r):
    """The labels of one row, or None when any is missing."""
    rec = {}
    for key, col in COLUMNS.items():
        code = r[col].strip()
        if not code:
            return None
        rec[key] = code[:DEPTH[key]]
    if not r["Amputation"].strip():
        return None
    rec["titles"] = {key: " ".join(r[col].split()) for key, col in TITLES.items()}
    rec["amputation"] = "yes" if float(r["Amputation"]) >= 1 else "no"
    return rec


def code_names(train, codes):
    """Per OIICS field, code -> "includes: <3 commonest detail titles>" from the training rows."""
    names = {}
    for f in COLUMNS:
        titles = {}
        for r in train:
            titles.setdefault(r[f], collections.Counter())[r["titles"][f]] += 1
        names[f] = {c: "any code not listed" if c == "Other" else
                    "includes: " + "; ".join(t for t, _ in titles[c].most_common(3)) for c in codes[f]}
    return names


def main():
    if not ZIP.exists():
        sys.exit(f"Missing {ZIP}. osha.gov blocks scripted downloads: download {URL} in a browser "
                 f"and save it as {ZIP}.")
    with zipfile.ZipFile(ZIP) as z:
        reader = csv.DictReader(io.TextIOWrapper(z.open(MEMBER), encoding="utf-8-sig", newline=""))
        by_split, seen = {"train": [], "val": [], "test": []}, set()
        for r in reader:
            text = " ".join(r["Final Narrative"].split())
            month, _, year = map(int, r["EventDate"].split("/"))
            when = (year, month)
            key = common.norm_text(text)
            if len(text) < 20 or key in seen or when < OIICS3_START:
                continue
            rec = record(r)
            if rec is None:
                continue
            seen.add(key)
            name = "test" if when >= TEST_START else "val" if when >= VAL_START else "train"
            by_split[name].append({"text": common.mask_contacts(text), **rec})

    rng = random.Random(2025)
    sample = lambda rows, n: rng.sample(rows, min(n, len(rows)))
    splits = {name: sample(by_split[name], cap) for name, cap in
              [("train", TRAIN_CAP), ("val", VAL_CAP), ("test", TEST_CAP)]}
    codes = common.collapse_rare(splits, FIELDS)
    names = code_names(splits["train"], codes)

    # collapse_rare changes answers (only to the shorter "Other"), so measure after it. Characters / 4 is the
    # token estimate used for the other verticals.
    lengths = sorted(math.ceil((len(r["text"]) + len(json.dumps({f: r[f] for f in FIELDS}))) / 4) + INSTRUCTION_TOKENS
                     for rows in splits.values() for r in rows)
    p99 = lengths[int(0.99 * (len(lengths) - 1))]
    max_seq = (p99 // 128 + 1) * 128
    print(f"tokens narrative+answer+{INSTRUCTION_TOKENS}: p99 {p99}, max {lengths[-1]}, max_seq {max_seq}")
    small = max_seq <= 512
    run = {"max_seq": max_seq, "max_new_tokens": 160, "epochs": 2, "batch_size": 16 if small else 8,
           "grad_accum": 1 if small else 2, "zero_shot_max_new_tokens": 384, "zero_shot_limit": 500}
    common.write_split(HERE / "data", SYSTEM, FIELDS, splits, codes, DESCRIPTIONS, match="leading_code", run=run)
    # Truncated codes have no parent titles in the file, so the zero-shot prompt gets the commonest detail titles.
    schema_path = HERE / "data" / "schema.json"
    schema = json.loads(schema_path.read_text())
    for f, n in names.items():
        schema["fields"][f]["names"] = n
    schema_path.write_text(json.dumps(schema, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
