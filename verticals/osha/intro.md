A LoRA adapter that turns [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a coder for OSHA severe injury reports. The model reads the narrative of a report and replies with one JSON record: how the injury happened, what caused it, its nature, the body part and whether it was an amputation.

## Output

One JSON object with these fields. The four OIICS fields hold a code only, as a string. A code seen in fewer than 20 training rows is `Other`.

- `event`: OIICS 3.0 event or exposure group, 3 digits. How the injury happened (58 values, for example `431` fall on the same level).
- `source`: OIICS 3.0 source group, 2 digits. The object, substance or person that directly produced the injury (46 values).
- `nature`: OIICS 3.0 nature of injury, 3 digits (30 values, for example `124` fractures).
- `part_of_body`: OIICS 3.0 part of body, 3 digits (64 values).
- `amputation`: `yes` or `no`.

## Data preparation

The source is OSHA's Severe Injury Reports, the file `January2015toDecember2025.zip` from [osha.gov/severe-injury-reports](https://www.osha.gov/severe-injury-reports). It holds 106,827 reports. Employers file the reports and OSHA cleans them of personal data and codes them with OIICS, the Occupational Injury and Illness Classification System.

- Only reports with an event date in 2024 or 2025 are used. On 1 January 2024 OSHA moved from OIICS 2.01 to OIICS 3.0. Codes were renumbered (fractures were `111` and are now `124`), and the file has no crosswalk. Labels from 2015 to 2023 are in a different code system from the test labels, so they are left out. A first build on 2015-2023 gave 41% `Other` in the test nature field.
- The split is by event date. Training is January 2024 to August 2025 (15,569 rows, all that exist). Validation is September 2025 (500 rows, sampled). Test is October to December 2025 (2,000 rows, sampled).
- OIICS is hierarchical by digit. Event, nature and body part are cut to 3 digits, source to 2. The file has titles for detail codes only, not for these parent groups, so the answer is the code with no title. For the base-model comparison only, the prompt lists each code with the three commonest detail titles under it.
- A code with fewer than 20 training rows becomes `Other`. In the test set that is 3.0% of events, 0.7% of sources, 1.5% of natures and 2.0% of body parts.
- Dropped rows: a repeated narrative (the first copy is kept), a narrative under 20 characters, a row missing any of the five labels.
- Email addresses and phone numbers are masked. Only the narrative and the codes are used. Employer name, address and dates are not part of the training data.

## Limits

- The codes are parent groups with no official titles in the data. A model that reads them has to learn what a code such as `652` means from examples.
- Narratives are short and often leave out detail that decides the code, for example which object was the source. Event and source are the hardest fields.
- The data covers incidents under federal OSHA jurisdiction. State-plan states are not in it. Only 2024 and 2025 events are used, so training has 15.6 thousand rows.
- Employers write the narratives, and OSHA edits them. OSHA says it removes personal data. A scan found no personal names, but this is not checked row by row.
- The model reproduces OIICS coding. Do not use it as a finding about fault, cause or compliance.
- English only. Other sources of injury text are untested.

## Data and licence

OSHA publishes the Severe Injury Reports as US federal government data. The file carries no licence or copyright notice. The US Department of Labor treats its own materials as public domain and asks that they not be used in a way that implies endorsement. Federal works are not under copyright in the US (17 USC 105). The narratives start as employer reports. This model was trained on data published by the U.S. Department of Labor (OSHA).

This is an independent project. OSHA and the Department of Labor did not make, review or endorse it. It uses no DOL or OSHA seal or logo.
