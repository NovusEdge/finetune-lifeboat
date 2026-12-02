# Vertical models

Three LoRA adapters on Qwen3.5-9B. Each reads an incident narrative and replies with one JSON record of codes.

| Name | Task | Source |
|---|---|---|
| `ntsb` | aviation accident narrative to 7 NTSB codes | [FuzzyLabs/ntsb-accident-extraction](https://huggingface.co/datasets/FuzzyLabs/ntsb-accident-extraction) (CC0), built from NTSB's public database |
| `osha` | severe injury report to 4 OIICS 3.0 codes and amputation | OSHA Severe Injury Reports, 2024-2025 |
| `msha` | mine accident report to 6 MSHA codes | MSHA Open Government Data, Accident Injuries, 2010-2025 |

The codes and the NTSB narratives are US federal government works, public domain in the US (17 USC 105). The OSHA and MSHA narratives start as employer and mine-operator reports; whether 17 USC 105 covers them is not established. `verticals/<name>/intro.md` holds each model's data notes and limits. Nothing here is made, reviewed or endorsed by NTSB, OSHA or MSHA.

## 1. Prepare the data

Each `prepare.py` writes `verticals/<name>/data/` (`train`, `val`, `test` as chat jsonl, and `schema.json`). Run them from the repo root.

```sh
python3 -I verticals/ntsb/prepare.py    # downloads raw.jsonl from Hugging Face; standard library only
```

OSHA blocks scripted downloads. Download `https://www.osha.gov/sites/default/files/January2015toDecember2025.zip` in a browser and save it as `verticals/osha/raw/osha.zip`. Then:

```sh
python3 -I verticals/osha/prepare.py    # standard library only
```

MSHA needs spaCy to mask person names. This command installs it for this run only, in no project (about 7 minutes):

```sh
uv run --no-project --python 3.12 --with spacy==3.8.18 --with "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" python -I verticals/msha/prepare.py
```

`verticals/run.sh` runs the NTSB and OSHA prepare step itself when `data/schema.json` is missing. For MSHA it stops with a message instead, and OSHA still needs its zip, so prepare those two first.

The source files change over time, so a rebuild from a later download gives different rows. The build used these files (SHA-256):

| File | SHA-256 |
|---|---|
| `osha.zip` | `460693a5c0348b14407ac567d946156b0baf35fd958559939e07534f80b6a4f9` |
| `Accidents.zip` (snapshot dated 2026-11-27) | `eddc55ae0c9dca3ca8060f375d4b89edf5480892781ab56f2d4c3032682b0e5d` |
| NTSB `raw.jsonl` | `3638f76ca3b6bc98a019af5309caf80ec2749205115b90090d5e594517eac6d4` |

## 2. Train and evaluate

One A100 40GB. `demo/README.md` describes the environment (`uv sync --python 3.12` in `demo/`).

```sh
verticals/run.sh ntsb osha msha
```

Per vertical it trains the LoRA on `train.jsonl`, scores it on the full test set, then scores the base model prompted with the schema on the first `zero_shot_limit` test rows. Re-running skips every step whose output exists. Results go to `verticals/<name>/results/` and the adapter to `verticals/<name>/adapter/`. Both are gitignored.

## 3. Write the model card

```sh
python3 -I verticals/card.py ntsb
```

It writes `verticals/<name>/MODEL_CARD.md` and copies it to `verticals/<name>/adapter/README.md`, the file Hugging Face shows. The results table re-scores the LoRA's stored answers on the same rows the base model saw, so the comparison is like for like. The card text comes from `verticals/<name>/intro.md`.

Check the script with `python3 -I verticals/test_card.py`.
