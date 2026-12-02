A LoRA adapter that turns [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a coder for NTSB aviation accident reports. The model reads the narrative of an accident report and replies with one JSON record of seven codes, such as the defining event, the phase of flight and the finding.

## Output

One JSON object with these fields. Each value is an NTSB label. A value seen in fewer than 20 training rows is `Other`.

- `defining_event`: the occurrence NTSB marked as defining for the accident (37 values, for example `Loss of control on ground`, `Aerodynamic stall/spin`).
- `defining_phase`: the phase of flight of that event (31 values, for example `Takeoff`, `Landing-flare/touchdown`).
- `highest_injury`: the highest injury level on board (`None`, `Minor`, `Serious`, `Fatal`, `Other`).
- `damage`: damage to the aircraft (`Minor`, `Substantial`, `Destroyed`, `Unknown`).
- `finding_domain`: the domain of the cause or factor finding (`Personnel issues`, `Aircraft`, `Not determined`).
- `finding_what`: what the finding concerns (13 values, for example `Aircraft control`, `Fuel`).
- `purpose_of_flight`: why the flight was made (19 values, for example `Personal`, `Instructional`).

## Data preparation

The source is [FuzzyLabs/ntsb-accident-extraction](https://huggingface.co/datasets/FuzzyLabs/ntsb-accident-extraction), which holds NTSB's aviation accident narratives with their coded fields. The dataset has no dates, so its own split is kept: 9,172 rows for training, 500 for validation and 600 for testing.

- About 11% of reports have an `ADDITIONAL INFORMATION` section, usually FAA publication text. The text from it onward is removed.
- A narrative longer than 8,000 characters is cut at the last space before that point. This cuts 1,266 of 10,272 narratives (12%). The cut part is usually the later factual sections: medical, tests and research, and wreckage. This keeps every row under 2,560 tokens.
- The first defining occurrence gives the event and phase. A missing injury, damage or purpose is `Unknown`. A missing finding is `Not determined`.
- A value with fewer than 20 training rows becomes `Other` in every split.
- No rows were dropped.

## Limits

- Injury and damage are mostly written in the narrative ("The commercial pilot and passenger were seriously injured", "The airplane sustained substantial damage"). Those two fields are close to reading, not judging.
- Findings are the investigators' judgement, made with evidence that is not in the narrative. `finding_domain` and `finding_what` are the hardest fields, and the adapter's answers there are a guess from the text.
- The model copies NTSB's coding scheme. It does not find causes and must not be used for safety or investigation decisions.
- 49 USC 1154(b) bars the Board's accident reports, including probable-cause determinations, from use as evidence in a civil suit for damages. 49 CFR 835.2 treats investigators' factual accident reports separately, and they are admissible. The model's output is neither: do not present it as an NTSB finding or determination.
- The test set has 600 rows, so a score moves by a few points with a different sample. Rare codes have few test rows.
- English only. All results are on NTSB narratives; other aviation reports are untested. Narratives contain aircraft registration numbers.

## Data and licence

The narratives and codes come from the NTSB Aviation Accident Database. They are works of the US federal government, which are not under copyright in the US (17 USC 105). FuzzyLabs republished them as [FuzzyLabs/ntsb-accident-extraction](https://huggingface.co/datasets/FuzzyLabs/ntsb-accident-extraction) under CC0-1.0. This model contains public domain data from the National Transportation Safety Board.

This is an independent project. The NTSB did not make, review or endorse it. It uses no NTSB logo or seal.
