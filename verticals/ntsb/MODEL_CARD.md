---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: peft
pipeline_tag: text-generation
language:
- en
datasets:
- FuzzyLabs/ntsb-accident-extraction
tags:
- lora
- peft
- unsloth
- information-extraction
- aviation
- ntsb
model-index:
- name: Qwen3.5-9B-ntsb-LoRA
  results:
  - task:
      type: text-generation
      name: NTSB aviation accident coding
    dataset:
      type: FuzzyLabs/ntsb-accident-extraction
      name: NTSB aviation accident narratives
      split: test
    metrics:
    - type: exact_match
      name: record exact match (600 test rows)
      value: 0.1750
    - type: accuracy
      name: mean field accuracy (600 test rows)
      value: 0.7369
---

# Qwen3.5-9B ntsb LoRA

A LoRA adapter that turns [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a coder for NTSB aviation accident reports. The model reads the narrative of an accident report and replies with one JSON record of seven codes, such as the defining event, the phase of flight and the finding.

On 600 held-out test narratives it gets 17.5% of records exactly right and 73.7% mean field accuracy. The same base model, prompted with every allowed code, gets 1.7% and 55.1%. Training took 59 minutes on one NVIDIA A100-SXM4-40GB.

Training and evaluation code: [NovusEdge/finetune-lifeboat](https://github.com/NovusEdge/finetune-lifeboat), in `verticals/`.

## Output

One JSON object with these fields. Each value is an NTSB label. A value seen in fewer than 20 training rows is `Other`.

- `defining_event`: the occurrence NTSB marked as defining for the accident (37 values, for example `Loss of control on ground`, `Aerodynamic stall/spin`).
- `defining_phase`: the phase of flight of that event (31 values, for example `Takeoff`, `Landing-flare/touchdown`).
- `highest_injury`: the highest injury level on board (`None`, `Minor`, `Serious`, `Fatal`, `Other`).
- `damage`: damage to the aircraft (`Minor`, `Substantial`, `Destroyed`, `Unknown`).
- `finding_domain`: the domain of the cause or factor finding (`Personnel issues`, `Aircraft`, `Not determined`).
- `finding_what`: what the finding concerns (13 values, for example `Aircraft control`, `Fuel`).
- `purpose_of_flight`: why the flight was made (19 values, for example `Personal`, `Instructional`).

## Results

Both models ran with greedy decoding and thinking mode off. The base model was prompted with the field list, every allowed code and, where the data has them, short code descriptions. The adapter gets only the one-line system prompt it was trained with.

**All 600 test rows.** Both models ran on the whole test set. The LoRA's stored answers were scored again here. Both columns come from the same scorer on the same rows. A field counts as right when its code matches the gold code. "Train-majority code" is the score of always answering the commonest training code.

| Field | Train-majority code | Base model | LoRA |
|---|---|---|---|
| defining_event | 19.3% | 36.2% | **56.8%** |
| defining_phase | 13.2% | 46.2% | **60.8%** |
| highest_injury | 50.5% | 90.7% | **91.2%** |
| damage | 88.8% | 91.2% | **97.8%** |
| finding_domain | 50.2% | 42.7% | **62.7%** |
| finding_what | 27.7% | 23.3% | **54.7%** |
| purpose_of_flight | 69.7% | 55.7% | **91.8%** |
| **Mean of fields** | 45.6% | 55.1% | **73.7%** |
| **Record exact match** | 2.5% | 1.7% | **17.5%** |
| Codes outside the allowed list | n/a | 1.6% | 0.0% |
| Replies that are not valid JSON | n/a | 0.0% | 0.0% |

**LoRA on the whole test set, 600 rows.** This is the same set as above, with macro-F1 added.

| Field | Train-majority code | LoRA | LoRA macro-F1 |
|---|---|---|---|
| defining_event | 19.3% | 56.8% | 0.389 |
| defining_phase | 13.2% | 60.8% | 0.496 |
| highest_injury | 50.5% | 91.2% | 0.892 |
| damage | 88.8% | 97.8% | 0.971 |
| finding_domain | 50.2% | 62.7% | 0.637 |
| finding_what | 27.7% | 54.7% | 0.422 |
| purpose_of_flight | 69.7% | 91.8% | 0.706 |
| **Record exact match** | 2.5% | **17.5%** | |
| **Mean of fields** | | **73.7%** | |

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
model = PeftModel.from_pretrained(model, "NovusEdge/Qwen3.5-9B-ntsb-LoRA")

SYSTEM = 'Code this NTSB aviation accident narrative. Reply with one JSON object and nothing else.'


def code(text):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens=256, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


narrative = 'The student pilot reported that during the landing touchdown, she landed "a bit hard," and the forward momentum caused the nose of the airplane to contact the runway. A postflight inspection revealed substantial damage to the right aft wing strut and to the fuselage underneath the rudder pedals. \n\nThe student pilot reported no pre-impact mechanical failures or malfunctions with the airframe or engine that would have precluded normal operation.'
print(code(narrative))
# {"defining_event": "Hard landing", "defining_phase": "Landing-flare/touchdown", "highest_injury": "None", "damage": "Substantial", "finding_domain": "Aircraft", "finding_what": "Landing flare", "purpose_of_flight": "Instructional"}
```

The last line is the adapter's answer to that narrative in the evaluation run. The reply is a JSON object; parse it with `json.loads` and check each code against the allowed list, because a code outside the list is possible.

## Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3.5-9B, bf16, no quantisation |
| Adapted modules | MLP `gate/up/down_proj` in all 32 layers; `q/k/v/o_proj` in the 8 full-attention layers. The Gated DeltaNet layers are not adapted. |
| LoRA | rank 16, alpha 16, dropout 0; 29.1M trainable parameters (0.31%) |
| Data | 9,172 training rows; 500 validation rows |
| Loss | supervised fine-tuning, on the JSON answer tokens only |
| Schedule | 2 epochs, learning rate 0.0002, cosine, 5% warmup, batch 4, gradient accumulation 4, seed 3407 |
| Max sequence length | 2,560 tokens; training rows longer than that: 0 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, 3,553 s (59 min) wall time, 27.6 GB peak memory |
| Software | Unsloth 2026.11.13, transformers 5.17.0, peft 0.22.0, torch 2.14.1 |

Every training label comes from the source agency's own coding. No model-generated labels were used.

## Data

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

The adapter is released under Apache-2.0, the base model's licence.

The narratives and codes come from the NTSB Aviation Accident Database. They are works of the US federal government, which are not under copyright in the US (17 USC 105). FuzzyLabs republished them as [FuzzyLabs/ntsb-accident-extraction](https://huggingface.co/datasets/FuzzyLabs/ntsb-accident-extraction) under CC0-1.0. This model contains public domain data from the National Transportation Safety Board.

This is an independent project. The NTSB did not make, review or endorse it. It uses no NTSB logo or seal.
