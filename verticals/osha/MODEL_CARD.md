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
- workplace-safety
- osha
model-index:
- name: Qwen3.5-9B-osha-LoRA
  results:
  - task:
      type: text-generation
      name: OSHA severe injury coding
    dataset:
      type: osha
      name: OSHA Severe Injury Reports 2024-2025
      split: test
    metrics:
    - type: exact_match
      name: record exact match (2,000 test rows)
      value: 0.5980
    - type: accuracy
      name: mean field accuracy (2,000 test rows)
      value: 0.8855
---

# Qwen3.5-9B osha LoRA

A LoRA adapter that turns [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a coder for OSHA severe injury reports. The model reads the narrative of a report and replies with one JSON record: how the injury happened, what caused it, its nature, the body part and whether it was an amputation.

On 500 held-out test narratives it gets 58.2% of records exactly right and 88.0% mean field accuracy. The same base model, prompted with every allowed code, gets 12.0% and 64.1%. Training took 17 minutes on one NVIDIA A100-SXM4-40GB.

Training and evaluation code: [NovusEdge/finetune-lifeboat](https://github.com/NovusEdge/finetune-lifeboat), in `verticals/`.

## Output

One JSON object with these fields. The four OIICS fields hold a code only, as a string. A code seen in fewer than 20 training rows is `Other`.

- `event`: OIICS 3.0 event or exposure group, 3 digits. How the injury happened (58 values, for example `431` fall on the same level).
- `source`: OIICS 3.0 source group, 2 digits. The object, substance or person that directly produced the injury (46 values).
- `nature`: OIICS 3.0 nature of injury, 3 digits (30 values, for example `124` fractures).
- `part_of_body`: OIICS 3.0 part of body, 3 digits (64 values).
- `amputation`: `yes` or `no`.

## Results

Both models ran with greedy decoding and thinking mode off. The base model was prompted with the field list, every allowed code and, where the data has them, short code descriptions. The adapter gets only the one-line system prompt it was trained with.

**Same 500 test rows.** The base model was run on the first 500 test rows only, because its prompt is long. The LoRA's stored answers on those same rows were scored again here. Both columns come from the same scorer on the same rows. A field counts as right when its code matches the gold code. "Train-majority code" is the score of always answering the commonest training code.

| Field | Train-majority code | Base model | LoRA |
|---|---|---|---|
| event | 17.2% | 40.8% | **74.8%** |
| source | 19.4% | 49.2% | **81.6%** |
| nature | 37.0% | 72.2% | **92.6%** |
| part_of_body | 28.4% | 58.8% | **91.4%** |
| amputation | 73.6% | 99.6% | **99.6%** |
| **Mean of fields** | 35.1% | 64.1% | **88.0%** |
| **Record exact match** | 0.0% | 12.0% | **58.2%** |
| Codes outside the allowed list | n/a | 0.5% | 0.0% |
| Replies that are not valid JSON | n/a | 0.0% | 0.0% |

**LoRA on the whole test set, 2,000 rows.**

| Field | Train-majority code | LoRA | LoRA macro-F1 |
|---|---|---|---|
| event | 16.9% | 77.9% | 0.608 |
| source | 18.6% | 80.6% | 0.691 |
| nature | 37.0% | 93.8% | 0.766 |
| part_of_body | 27.8% | 91.1% | 0.814 |
| amputation | 74.3% | 99.4% | 0.992 |
| **Record exact match** | 0.1% | **59.8%** | |
| **Mean of fields** | | **88.6%** | |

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
model = PeftModel.from_pretrained(model, "NovusEdge/Qwen3.5-9B-osha-LoRA")

SYSTEM = 'Code this OSHA severe injury report. Reply with one JSON object and nothing else.'


def code(text):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens=160, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


narrative = 'An employee tripped and fell while walking to a time clock. She suffered fractures to her left shoulder and right kneecap. She was hospitalized and required surgery.'
print(code(narrative))
# {"event": "431", "source": "66", "nature": "124", "part_of_body": "849", "amputation": "no"}
```

The last line is the adapter's answer to that narrative in the evaluation run. The reply is a JSON object; parse it with `json.loads` and check each code against the allowed list, because a code outside the list is possible.

## Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3.5-9B, bf16, no quantisation |
| Adapted modules | MLP `gate/up/down_proj` in all 32 layers; `q/k/v/o_proj` in the 8 full-attention layers. The Gated DeltaNet layers are not adapted. |
| LoRA | rank 16, alpha 16, dropout 0; 29.1M trainable parameters (0.31%) |
| Data | 15,569 training rows; 500 validation rows |
| Loss | supervised fine-tuning, on the JSON answer tokens only |
| Schedule | 2 epochs, learning rate 0.0002, cosine, 5% warmup, batch 16, gradient accumulation 1, seed 3407 |
| Max sequence length | 256 tokens; training rows longer than that: 1 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, 1,001 s (17 min) wall time, 30.4 GB peak memory |
| Software | Unsloth 2026.11.13, transformers 5.17.0, peft 0.22.0, torch 2.14.1 |

Every training label comes from the source agency's own coding. No model-generated labels were used.

## Data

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

The adapter is released under Apache-2.0, the base model's licence.

OSHA publishes the Severe Injury Reports as US federal government data. The file carries no licence or copyright notice. The US Department of Labor treats its own materials as public domain and asks that they not be used in a way that implies endorsement. Federal works are not under copyright in the US (17 USC 105). The narratives start as employer reports. This model was trained on data published by the U.S. Department of Labor (OSHA).

This is an independent project. OSHA and the Department of Labor did not make, review or endorse it. It uses no DOL or OSHA seal or logo.
