A LoRA adapter that turns [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a coder for MSHA mine accident reports. The model reads the narrative of an accident, injury or illness report from a mine and replies with one JSON record of six MSHA codes.

## Output

One JSON object with these fields. Each value is an MSHA code and its label, for example `180 CUT,LACER,PUNCT-OPN WOUND`. When nobody was injured (accident type `44`), the source, nature, body part and activity are `none`. A value seen in fewer than 20 training rows is `Other`.

- `accident_type`: how the accident happened (35 values, for example `05 Struck by flying object`).
- `injury_source`: the object, substance or motion that injured the person (94 values).
- `nature_injury`: the physical nature of the injury (30 values).
- `injured_body_part`: the body part injured (42 values).
- `activity`: what the person was doing (69 values, for example `030 Hand tools (not powered)`).
- `degree_injury`: how severe the injury was (11 values, for example `03 DAYS AWAY FROM WORK ONLY`).

## Data preparation

The source is MSHA's Open Government Data set Accident Injuries, [Accidents.zip](https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip). Mine operators and contractors write the narratives on MSHA Form 7000-1.

- The split is by calendar year. Training is 2010 to 2023, validation is 2024 and test is 2025.
- The training years hold about 109,000 usable rows. A random sample of 30,000 is used, which keeps the natural spread of codes. Validation and test are random samples of 500 and 2,000.
- Dropped rows: a repeated narrative (the first copy is kept, because boilerplate repeats with conflicting labels), a narrative under 20 characters, a row with a missing label for any reason other than "nobody was injured".
- A code with fewer than 20 training rows becomes `Other`.
- Names are masked, because MSHA does not remove them. Phone numbers and email addresses become `[PHONE]` and `[EMAIL]`. The spaCy `en_core_web_sm` model finds person names and they become `[NAME]`. Rules then change the result: a name is kept as text when one of its words is ordinary vocabulary (for example `hose`), when it is a known equipment maker such as John Deere, or when it is a date. Initials and degrees are ignored when judging a name. A word after Dr, Mr, Mrs, Ms or Miss is masked. The final build replaces 378 spans with `[NAME]`; most are not names (see the hand check below).
- A last gate drops any row that still looks like it holds a name or a social security number (an initial and a rare surname, a rare word that opens a clause with a person verb, a rare word before M.D., a rare word next to `[NAME]`, `SSN` followed by digits). It dropped 162 rows: 151 of 30,000 training rows, 2 of 500 validation rows and 9 of 2,000 test rows. The final sets are 29,849, 498 and 1,991 rows.
- Hand check. In an earlier build, 1,000 random training rows were read in full and held 0 personal names (at most 3 per 1,000 rows at 95% confidence). Pattern checks over all 32,500 rows of that build found 9 leaked name mentions in 9 rows (0.28 per 1,000) and 2 partial social security numbers. The filter and the gate above were added because of them. In the final build none of those known leaks remains, and an independent copy of the gate flags 0 rows. The 1,000-row read was not repeated on the final build. Most masked spans in the earlier build were not names: 326 of 349 were equipment, mines, places, drugs or job titles. Some words are therefore hidden behind `[NAME]`.
- The prepared data is not published. `verticals/msha/prepare.py` rebuilds it from the MSHA file.

## Limits

- A few personal names may remain. The hand check and the gate lower the rate. They do not make it zero.
- Narratives are short, in capitals, and full of abbreviations ("EE", "NEC"). Some are in Spanish. The model is trained on this style only.
- Operators write the narratives, so they differ in detail and care. Several of the six codes depend on facts the narrative may omit.
- The model reproduces MSHA's coding. Do not use it as a finding about fault, cause or compliance.
- Test results are on 2025 reports from the same MSHA system. Other years and other countries are untested.

## Data and licence

MSHA publishes Accident Injuries as US federal government open data. The files carry no licence or copyright notice. The US Department of Labor treats its own materials as public domain and asks that they not be used in a way that implies endorsement. Federal works are not under copyright in the US (17 USC 105), but mine operators and contractors wrote the narratives, and MSHA does not edit them. This model was trained on data published by the U.S. Department of Labor (MSHA).

This is an independent project. MSHA and the Department of Labor did not make, review or endorse it. It uses no DOL or MSHA seal or logo.
