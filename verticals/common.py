"""Helpers shared by the vertical prepare scripts. Standard library only; mask_names imports spaCy when called."""
import collections
import json
import pathlib
import re
import urllib.request


def download(url, path):
    path = pathlib.Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def chat(system, text, record):
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps(record, ensure_ascii=False)}]}


def write_jsonl(path, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def collapse_rare(splits, fields, min_count=20, other="Other"):
    """Replace values seen fewer than min_count times in splits['train'] with `other`, in every split.

    Returns the code list per field, most frequent first."""
    codes = {}
    for f in fields:
        counts = collections.Counter(r[f] for r in splits["train"])
        keep = {v for v, n in counts.items() if n >= min_count}
        for rows in splits.values():
            for r in rows:
                if r[f] not in keep:
                    r[f] = other
        counts = collections.Counter(r[f] for r in splits["train"])
        codes[f] = [v for v, _ in counts.most_common()]
    return codes


def norm_text(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def mask_contacts(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    return re.sub(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b", "[PHONE]", text)


TITLED = re.compile(r"\b((?:Dr|Mr|Mrs|Ms|Miss)\.?\s+)([A-Z][a-z]+)")
# Words that follow "Dr." because it abbreviates "drive" or "doctor" at a sentence end, not because they are names.
NOT_NAMES = {w.lower() for w in """This That These Those The A An He She They It We I His Her Their Our Its You Who
    After Before Never Always Then When While Once Also But And Or So If As At On In To For With Without By Of From
    Rx Diagnosed Family Evaluation Appt Appointment Report Reports Note Notes Visit Office Employee Employees Miner
    Injured Exam Examined Released Stated Said Told Advised Cleared Referred Sent Saw Checked Ordered Prescribed
    Treated Returned Released Follow Followup Employer Company Mine Hospital Clinic Work Duty Restrictions Slip
    Slips Form Forms Doctor Physician Patient Visits Out Off Back Not No Yes Was Is Has Had Did Does Will Would
    January February March April May June July August September October November December Monday Tuesday
    Wednesday Thursday Friday Saturday Sunday""".split()}


DEGREES = {"md", "dr", "mr", "mrs", "ms", "jr", "sr", "phd"}


def mask_names(texts, keep=frozenset(), common_min=20):
    """Replace PERSON entities in texts with [NAME]. Returns (new texts, number of spans replaced).

    Needs spaCy and en_core_web_sm, imported here so the other prepare scripts stay standard-library only.
    The small model tags job titles, tools and body parts as PERSON in this all-caps, abbreviation-heavy text
    ("Driver", "hose", "Knee"), so a span is kept when any of its words appears lower-case at least
    `common_min` times in texts: ordinary vocabulary, where real surnames almost never are. Dates, single-letter
    initials and degrees ("M.D.") are ignored when judging a span, so "J. Q. Sample" and "7/7/11 Dana" are
    masked. Spans containing a `keep` term (equipment makers, product names) are kept. A mixed span such as
    "Pat Example" stays unmasked here; drop_leaks catches what is left."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
    lower = collections.Counter(w for t in texts for w in re.findall(r"\b[a-z]+\b", t))
    keep_rx = [re.compile(rf"\b{re.escape(k)}\b") for k in keep]

    def is_name(span):
        if any(rx.search(span.lower()) for rx in keep_rx):
            return False
        words = [w for w in re.findall(r"[A-Za-z]+", re.sub(r"\S*\d\S*", " ", span))
                 if len(w) > 1 and w.lower() not in DEGREES]
        return bool(words) and not any(lower[w.lower()] >= common_min for w in words)
    out, count = [], 0
    for text, doc in zip(texts, nlp.pipe(texts, batch_size=256)):
        parts, last = [], 0
        for ent in doc.ents:
            if ent.label_ == "PERSON" and is_name(ent.text):
                parts += [text[last:ent.start_char], "[NAME]"]
                last, count = ent.end_char, count + 1
        text = "".join(parts) + text[last:]
        hits = []

        def titled(m):
            if m[2].lower() in NOT_NAMES:
                return m[0]
            hits.append(m)
            return m[1] + "[NAME]"
        out.append(TITLED.sub(titled, text))
        count += len(hits)
    return out, count


def write_split(out, system, fields, splits, codes, descriptions, run, match=None):
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", [chat(system, r["text"], {f: r[f] for f in fields}) for r in rows])
    spec = lambda f: {"multi": False, "description": descriptions[f], "codes": codes[f],
                      **({"match": match} if match else {})}
    schema = {"fields": {f: spec(f) for f in fields}, "run": run}
    (out / "schema.json").write_text(json.dumps(schema, indent=1, ensure_ascii=False) + "\n")
    print({name: len(rows) for name, rows in splits.items()}, {f: len(c) for f, c in codes.items()})


_PERSON_VERBS = (r"was|had|has|is|told|said|stated|lost|tried|went|felt|got|fell|slipped|assisted|helped|asked|called|"
                 r"reported|noticed|did|would")
LEAK_RULES = {
    # "C. Sample", "J. Q. Sample": an initial before a surname that is not ordinary vocabulary
    "initial_surname": (re.compile(r"\b(?:[A-Z]\.\s?)+([A-Z][a-z]{2,})\b"), 1),
    # "Dana was", "Sample had", "Sam told": an uncommon capitalised word opening a clause with a person verb
    "name_subject": (re.compile(rf"(?:^|[.!?;:]\s+|\d\s+)([A-Z][a-z]+)\s+(?:{_PERSON_VERBS})\b"), 1),
    # "Pat Example M.D.", "[NAME] Example, MD": the unmasked half of a name before a degree
    "degree": (re.compile(r"\b([A-Z][a-z]+),?\s+(?:M\.D\.|MD|D\.O\.|PA-C|DC)(?![A-Za-z])"), None),
    # "[NAME] Volunteer": a capitalised word glued to a mask
    "name_neighbour": (re.compile(r"\[NAME\],?\s+([A-Z][a-z]+)\b"), 1),
    "ssn": (re.compile(r"\bSSN\s*#?:?\s*\d{3,4}\b|\bSSN\b[^.]{0,20}\d{3,}", re.I), None),
}


def drop_leaks(splits, common_min=20):
    """Remove rows whose text still looks like it carries a name or SSN after masking; print drops per split.

    Standard library only. "Uncommon" means seen lower-case fewer than `common_min` times across all splits,
    the same test mask_names uses. Rules over-flag a little (company names, "Schindler was called"); dropping
    those rows costs far less than a leaked name."""
    texts = [r["text"] for rows in splits.values() for r in rows]
    lower = collections.Counter(w for t in texts for w in re.findall(r"\b[a-z]+\b", t))
    rare = lambda w: lower[w.lower()] < common_min

    def flagged(text):
        return any(g is None or rare(m[g]) for rx, g in LEAK_RULES.values() for m in rx.finditer(text))

    for name, rows in splits.items():
        kept = [r for r in rows if not flagged(r["text"])]
        print(f"gate dropped {len(rows) - len(kept)} of {len(rows)} {name} rows")
        splits[name] = kept
