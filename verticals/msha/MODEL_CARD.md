---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- peft
- unsloth
- information-extraction
- mining
- msha
model-index:
- name: Qwen3.5-9B-msha-LoRA
  results:
  - task:
      type: text-generation
      name: MSHA mine accident coding
    dataset:
      type: msha
      name: MSHA Accident Injuries 2010-2025
      split: test
    metrics:
    - type: exact_match
      name: record exact match (1,991 test rows)
      value: 0.2411
    - type: accuracy
      name: mean field accuracy (1,991 test rows)
      value: 0.7322
---

# Qwen3.5-9B msha LoRA

A LoRA adapter that turns [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a coder for MSHA mine accident reports. The model reads the narrative of an accident, injury or illness report from a mine and replies with one JSON record of six MSHA codes.

On 500 held-out test narratives it gets 23.0% of records exactly right and 73.0% mean field accuracy. The same base model, prompted with every allowed code, gets 1.6% and 47.9%. Training took 42 minutes on one NVIDIA A100-SXM4-40GB.

Training and evaluation code: [NovusEdge/finetune-lifeboat](https://github.com/NovusEdge/finetune-lifeboat), in `verticals/`.

## Output

One JSON object with these fields. Each value is an MSHA code and its label, for example `180 CUT,LACER,PUNCT-OPN WOUND`. When nobody was injured (accident type `44`), the source, nature, body part and activity are `none`. A value seen in fewer than 20 training rows is `Other`.

- `accident_type`: how the accident happened (35 values, for example `05 Struck by flying object`).
- `injury_source`: the object, substance or motion that injured the person (94 values).
- `nature_injury`: the physical nature of the injury (30 values).
- `injured_body_part`: the body part injured (42 values).
- `activity`: what the person was doing (69 values, for example `030 Hand tools (not powered)`).
- `degree_injury`: how severe the injury was (11 values, for example `03 DAYS AWAY FROM WORK ONLY`).

## Results

Both models ran with greedy decoding and thinking mode off. The base model was prompted with the field list, every allowed code and, where the data has them, short code descriptions. The adapter gets only the one-line system prompt it was trained with.

**Same 500 test rows.** The base model was run on the first 500 test rows only, because its prompt is long. The LoRA's stored answers on those same rows were scored again here. Both columns come from the same scorer on the same rows. A field counts as right when its code matches the gold code. "Train-majority code" is the score of always answering the commonest training code.

| Field | Train-majority code | Base model | LoRA |
|---|---|---|---|
| accident_type | 8.4% | 38.4% | **76.4%** |
| injury_source | 9.8% | 30.8% | **69.6%** |
| nature_injury | 29.6% | 68.2% | **78.6%** |
| injured_body_part | 17.2% | 69.8% | **81.8%** |
| activity | 19.6% | 43.0% | **69.0%** |
| degree_injury | 34.2% | 37.0% | **62.6%** |
| **Mean of fields** | 19.8% | 47.9% | **73.0%** |
| **Record exact match** | 0.0% | 1.6% | **23.0%** |
| Codes outside the allowed list | n/a | 0.9% | 0.0% |
| Replies that are not valid JSON | n/a | 0.0% | 0.0% |

**LoRA on the whole test set, 1,991 rows.**

| Field | Train-majority code | LoRA | LoRA macro-F1 |
|---|---|---|---|
| accident_type | 8.8% | 75.7% | 0.631 |
| injury_source | 12.2% | 70.7% | 0.605 |
| nature_injury | 28.1% | 77.5% | 0.605 |
| injured_body_part | 17.1% | 82.0% | 0.623 |
| activity | 19.7% | 70.0% | 0.437 |
| degree_injury | 33.2% | 63.5% | 0.610 |
| **Record exact match** | 0.0% | **24.1%** | |
| **Mean of fields** | | **73.2%** | |

- Record exact match needs every field right at once, so it is far lower than the per-field scores.
- Macro-F1 averages over the codes present in the gold answers, so rare codes weigh as much as common ones.

## Use

The adapter was trained with the system prompt below and thinking mode off. Use both. The prompt carries no code list: the adapter learned the codes in training.

Load the base with `AutoModelForImageTextToText`, which is Qwen3.5's own architecture. `AutoModelForCausalLM` loads a text-only class whose layers are named differently: peft then warns about missing adapter keys and the adapter has no effect.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base = "Qwen/Qwen3.5-9B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "NovusEdge/Qwen3.5-9B-msha-LoRA")

SYSTEM = 'Code this MSHA mine accident report. Reply with one JSON object and nothing else.'


def code(text):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens=160, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


narrative = "Employee was striking a steel pin when a metal shard broke off and embedded in EE's leg.  After metal shard was removed, a stitch was required to close the laceration."
print(code(narrative))
# {"accident_type": "05 Struck by flying object", "injury_source": "088 METAL,NEC(PIPE,WIRE,NAIL)", "nature_injury": "180 CUT,LACER,PUNCT-OPN WOUND", "injured_body_part": "510 LEG, NEC", "activity": "030 Hand tools (not powered)", "degree_injury": "06 NO DYS AWY FRM WRK,NO RSTR ACT"}
```

The last line is the adapter's answer to that narrative in the evaluation run. The reply is a JSON object; parse it with `json.loads` and check each code against the allowed list, because a code outside the list is possible.

## Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3.5-9B, bf16, no quantisation |
| Adapted modules | MLP `gate/up/down_proj` in all 32 layers; `q/k/v/o_proj` in the 8 full-attention layers. The Gated DeltaNet layers are not adapted. |
| LoRA | rank 16, alpha 16, dropout 0; 29.1M trainable parameters (0.31%) |
| Data | 29,849 training rows; 498 validation rows |
| Loss | supervised fine-tuning, on the JSON answer tokens only |
| Schedule | 2 epochs, learning rate 0.0002, cosine, 5% warmup, batch 16, gradient accumulation 1, seed 3407 |
| Max sequence length | 512 tokens; training rows longer than that: 0 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, 2,501 s (42 min) wall time, 30.2 GB peak memory |
| Software | Unsloth 2026.11.13, transformers 5.17.0, peft 0.22.0, torch 2.14.1 |

Every training label comes from the source agency's own coding. No model-generated labels were used.

## Data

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

The adapter is released under Apache-2.0, the base model's licence.

MSHA publishes Accident Injuries as US federal government open data. The files carry no licence or copyright notice. The US Department of Labor treats its own materials as public domain and asks that they not be used in a way that implies endorsement. Federal works are not under copyright in the US (17 USC 105), but mine operators and contractors wrote the narratives, and MSHA does not edit them. This model was trained on data published by the U.S. Department of Labor (MSHA).

This is an independent project. MSHA and the Department of Labor did not make, review or endorse it. It uses no DOL or MSHA seal or logo.
