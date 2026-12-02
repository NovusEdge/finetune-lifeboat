"""Mining: MSHA accident narrative to accident type, injury source, nature, body part, activity and degree.

Source: MSHA Open Government Data, Accident Injuries (Accidents.zip, pipe-delimited, from 2000).
Split by calendar year: train 2010-2023, validation 2024, test 2025.
Run (spaCy masks person names; installed for this run only, in no project):
  uv run --no-project --python 3.12 --with spacy==3.8.18 --with "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" python -I verticals/msha/prepare.py
Writes verticals/msha/data/.
"""
import csv
import io
import pathlib
import random
import sys
import zipfile

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import common

URL = "https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip"
SYSTEM = "Code this MSHA mine accident report. Reply with one JSON object and nothing else."
COLUMNS = {"accident_type": "ACCIDENT_TYPE", "injury_source": "INJURY_SOURCE", "nature_injury": "NATURE_INJURY",
           "injured_body_part": "INJ_BODY_PART", "activity": "ACTIVITY", "degree_injury": "DEGREE_INJURY"}
DESCRIPTIONS = {
    "accident_type": "How the accident happened.",
    "injury_source": "The object, substance or motion that injured the person; none if nobody was injured.",
    "nature_injury": "Physical nature of the injury; none if nobody was injured.",
    "injured_body_part": "Body part injured; none if nobody was injured.",
    "activity": "What the person was doing; none if nobody was injured.",
    "degree_injury": "Severity of the injury.",
}
NO_INJURY = "44"  # "Accident type, without injuries": source, nature, body part and activity are blank by design
TRAIN_YEARS, VAL_YEAR, TEST_YEAR = range(2010, 2024), 2024, 2025
# Training years hold about 109k usable rows (110k raw, 2010-2023); a plain random 30k sample keeps one A100 run
# near an hour. It keeps the natural code distribution.
# Equipment makers and terms the NER model tags as people; they are not personal data.
KEEP = {"kennedy", "fletcher", "john deere", "barrick", "rotex", "millwright", "vsi", "metz", "alimak", "covid",
        "covid-19", "subject", "schindler", "shindler", "dewalt", "atv", "gfd", "xray", "mcelroy", "mach", "mech",
        "mgmt", "freezing", "chainsaw", "trucker", "serviceman", "workman", "leadman", "orthopedist", "moly"}
TRAIN_CAP, VAL_CAP, TEST_CAP = 30_000, 500, 2_000


def record(r):
    """One labelled row, or None when a label is missing for a reason other than 'nobody was injured'."""
    rec = {}
    for key, col in COLUMNS.items():
        code, label = r[col + "_CD"].strip(), r[col].strip()
        if code == "?":
            if r["ACCIDENT_TYPE_CD"].strip() != NO_INJURY or key in ("accident_type", "degree_injury"):
                return None
            rec[key] = "none"
        else:
            rec[key] = f"{code} {label}"
    return rec


def main():
    zpath = common.download(URL, HERE / "raw" / "Accidents.zip")
    with zipfile.ZipFile(zpath) as z:
        reader = csv.DictReader(io.TextIOWrapper(z.open("Accidents.txt"), encoding="latin-1", newline=""),
                                delimiter="|", quotechar='"')
        by_year, seen = {}, set()
        for r in reader:
            text = r["NARRATIVE"].strip()
            year = int(r["CAL_YR"])
            key = common.norm_text(text)
            # Boilerplate narratives repeat with conflicting labels; keep the first copy only.
            if len(text) < 20 or key in seen or not (TRAIN_YEARS.start <= year <= TEST_YEAR):
                continue
            rec = record(r)
            if rec is None:
                continue
            seen.add(key)
            by_year.setdefault(year, []).append({"text": common.mask_contacts(text), **rec})

    rng = random.Random(2025)
    sample = lambda rows, n: rng.sample(rows, min(n, len(rows)))
    splits = {"train": sample([r for y in TRAIN_YEARS for r in by_year.get(y, [])], TRAIN_CAP),
              "val": sample(by_year[VAL_YEAR], VAL_CAP), "test": sample(by_year[TEST_YEAR], TEST_CAP)}
    flat = [r for rows in splits.values() for r in rows]
    masked, n_masked = common.mask_names([r["text"] for r in flat], KEEP)
    for r, t in zip(flat, masked):
        r["text"] = t
    print("masked person-name spans:", n_masked)
    common.drop_leaks(splits)
    codes = common.collapse_rare(splits, list(COLUMNS))
    common.write_split(HERE / "data", SYSTEM, list(COLUMNS), splits, codes, DESCRIPTIONS,
                       match="leading_code",
                       run={"max_seq": 512, "max_new_tokens": 160, "epochs": 2, "batch_size": 16, "grad_accum": 1,
                            "zero_shot_max_new_tokens": 384, "zero_shot_limit": 500})


if __name__ == "__main__":
    main()
