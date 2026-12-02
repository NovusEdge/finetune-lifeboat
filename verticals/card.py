"""Model card for one vertical's LoRA adapter, built from its results.

Usage: python3 -I verticals/card.py ntsb
Reads verticals/<name>/{intro.md, data/, results/}. Writes verticals/<name>/MODEL_CARD.md and copies it to
verticals/<name>/adapter/README.md, the file Hugging Face shows. Standard library plus demo/metrics.py.

The base model saw only the first schema run.zero_shot_limit test rows, so the headline table re-scores the LoRA's
stored answers on those same rows with metrics.score_json. The LoRA's numbers over the whole test set follow in a
second table.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "demo"))
import metrics

BASE = "Qwen/Qwen3.5-9B"
# Per vertical: card title, front-matter domain tag, dataset name and, when it is on the Hub, its id.
VERTICALS = {
    "ntsb": {"domain": "aviation", "task": "NTSB aviation accident coding", "hub": "FuzzyLabs/ntsb-accident-extraction",
             "dataset": "NTSB aviation accident narratives"},
    "osha": {"domain": "workplace-safety", "task": "OSHA severe injury coding", "hub": None,
             "dataset": "OSHA Severe Injury Reports 2024-2025"},
    "msha": {"domain": "mining", "task": "MSHA mine accident coding", "hub": None,
             "dataset": "MSHA Accident Injuries 2010-2025"},
}
SECTIONS = ("Output", "Data preparation", "Limits", "Data and licence")


def pct(x):
    return f"{100 * x:.1f}%"


def headline(spec, s):
    """The score a field is judged by: accuracy, or F1 for a multi-valued field."""
    return s.get("accuracy", s.get("f1"))


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def read_rows(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


def split_intro(text):
    """The paragraph(s) before the first '## ' heading, and a dict of the '## ' sections after it."""
    head, *parts = re.split(r"^## (.+)$", text, flags=re.M)
    sections = {title.strip(): body.strip() for title, body in zip(parts[::2], parts[1::2])}
    missing = [s for s in SECTIONS if s not in sections]
    if missing:
        sys.exit(f"intro.md lacks sections: {', '.join(missing)}")
    return head.strip(), sections


def same_rows(lora_rows, base_rows, schema, n):
    """Score the LoRA on the first n test rows, the ones the base model was run on."""
    subset = lora_rows[:n]
    if base_rows is not None and [r["text"] for r in base_rows[:n]] != [r["text"] for r in subset]:
        sys.exit("A_base.jsonl and C_lora.jsonl do not start with the same test rows")
    _, summary = metrics.score_json([r["text"] for r in subset], [json.dumps(r["gold"]) for r in subset],
                                    [(r["predicted_text"], r["confidence"]) for r in subset], schema)
    return summary


def pins(root):
    """Pinned versions from demo/pyproject.toml, for the training table."""
    text = (root / "demo" / "pyproject.toml").read_text()
    ver = lambda pkg: re.search(rf'"{pkg}==([^"]+)"', text)[1]
    return f"Unsloth {ver('unsloth')}, transformers {ver('transformers')}, peft {ver('peft')}, torch {ver('torch')}"


def compare_table(schema, base, lora):
    """Base and LoRA summaries on the same rows; the majority column comes from the LoRA scoring of those rows."""
    fields = schema["fields"]
    rows = ["| Field | Train-majority code | Base model | LoRA |", "|---|---|---|---|"]
    for f, spec in fields.items():
        rows.append(f"| {f} | {pct(lora['fields'][f]['majority_baseline'])} | {pct(headline(spec, base['fields'][f]))} "
                    f"| **{pct(headline(spec, lora['fields'][f]))}** |")
    majority_mean = sum(lora["fields"][f]["majority_baseline"] for f in fields) / len(fields)
    rows += [f"| **Mean of fields** | {pct(majority_mean)} | {pct(base['field_score_mean'])} "
             f"| **{pct(lora['field_score_mean'])}** |",
             f"| **Record exact match** | {pct(lora['majority_record_exact_match'])} | {pct(base['record_exact_match'])} "
             f"| **{pct(lora['record_exact_match'])}** |",
             f"| Codes outside the allowed list | n/a | {pct(base['invalid_code_rate'])} | {pct(lora['invalid_code_rate'])} |",
             f"| Replies that are not valid JSON | n/a | {pct(base['parse_failure_rate'])} | {pct(lora['parse_failure_rate'])} |"]
    return "\n".join(rows)


def full_table(schema, lora):
    rows = ["| Field | Train-majority code | LoRA | LoRA macro-F1 |", "|---|---|---|---|"]
    for f, spec in schema["fields"].items():
        s = lora["fields"][f]
        f1 = f"{s['macro_f1']:.3f}" if "macro_f1" in s else "n/a"
        rows.append(f"| {f} | {pct(s['majority_baseline'])} | {pct(headline(spec, s))} | {f1} |")
    rows += [f"| **Record exact match** | {pct(lora['majority_record_exact_match'])} | "
             f"**{pct(lora['record_exact_match'])}** | |",
             f"| **Mean of fields** | | **{pct(lora['field_score_mean'])}** | |"]
    return "\n".join(rows)


def example(test_rows, lora_rows):
    """A short test narrative and the LoRA's real answer to it, for the Use snippet."""
    texts = [m["messages"][1]["content"] for m in test_rows]
    short = [i for i, t in enumerate(texts) if len(t) <= 800]
    i = short[0] if short else min(range(len(texts)), key=lambda k: len(texts[k]))
    answer = next((r["predicted_text"] for r in lora_rows if r["text"] == texts[i]), None)
    return texts[i], answer


def front_matter(name, meta, lora, full_n):
    ds = f"{meta['hub']}" if meta["hub"] else name
    datasets = f"datasets:\n- {meta['hub']}\n" if meta["hub"] else ""
    return f"""---
license: apache-2.0
base_model: {BASE}
library_name: peft
pipeline_tag: text-generation
language:
- en
{datasets}tags:
- lora
- peft
- unsloth
- information-extraction
- {meta['domain']}
- {name}
model-index:
- name: Qwen3.5-9B-{name}-LoRA
  results:
  - task:
      type: text-generation
      name: {meta['task']}
    dataset:
      type: {ds}
      name: {meta['dataset']}
      split: test
    metrics:
    - type: exact_match
      name: record exact match ({full_n:,} test rows)
      value: {lora['record_exact_match']:.4f}
    - type: accuracy
      name: mean field accuracy ({full_n:,} test rows)
      value: {lora['field_score_mean']:.4f}
---
"""


def use_section(name, system, max_new, narrative, answer):
    shown = f"# {answer}" if answer else "# prints one JSON record"
    return f'''## Use

The adapter was trained with the system prompt below and thinking mode off. Use both. The prompt carries no code list: the adapter learned the codes in training.

Load the base with `AutoModelForImageTextToText`, which is Qwen3.5's own architecture. `AutoModelForCausalLM` loads a text-only class whose layers are named differently: peft then warns about missing adapter keys and the adapter has no effect.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base = "{BASE}"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "NovusEdge/Qwen3.5-9B-{name}-LoRA")

SYSTEM = {system!r}


def code(text):
    messages = [{{"role": "system", "content": SYSTEM}}, {{"role": "user", "content": text}}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens={max_new}, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


narrative = {narrative!r}
print(code(narrative))
{shown}
```

The last line is the adapter's answer to that narrative in the evaluation run. The reply is a JSON object; parse it with `json.loads` and check each code against the allowed list, because a code outside the list is possible.
'''


def training_section(root, log, schema):
    a = log["args"]
    secs = log["wall_time_s"]
    steps = f"{a['batch_size']}, gradient accumulation {a.get('grad_accum', 1)}"
    trainable = "29.1M trainable parameters (0.31%)" if a["rank"] == 16 else f"rank {a['rank']}"
    return f"""## Training

| Setting | Value |
|---|---|
| Base model | {a['base']}, bf16, no quantisation |
| Adapted modules | MLP `gate/up/down_proj` in all 32 layers; `q/k/v/o_proj` in the 8 full-attention layers. The Gated DeltaNet layers are not adapted. |
| LoRA | rank {a['rank']}, alpha {a['rank']}, dropout 0; {trainable} |
| Data | {log['train_rows']:,} training rows; {log['val_rows']:,} validation rows |
| Loss | supervised fine-tuning, on the JSON answer tokens only |
| Schedule | {a['epochs']:g} epochs, learning rate {a['lr']:g}, cosine, 5% warmup, batch {steps}, seed {a['seed']} |
| Max sequence length | {a['max_seq']:,} tokens; training rows longer than that: {log['truncated_rows']} |
| Hardware | 1x {log['gpu']}, {secs:,.0f} s ({secs / 60:.0f} min) wall time, {log['peak_memory_gb']:.1f} GB peak memory |
| Software | {pins(root)} |

Every training label comes from the source agency's own coding. No model-generated labels were used.
"""


def build(name, root=HERE.parent, vroot=None):
    vdir = (vroot or root / "verticals") / name
    meta = VERTICALS[name]
    schema = read_json(vdir / "data" / "schema.json")
    res = vdir / "results"
    for need in ("A_base.summary.json", "C_lora.summary.json", "C_train_log.json", "C_lora.jsonl"):
        if not (res / need).exists():
            sys.exit(f"{res / need} is missing; run verticals/run.sh {name} first")
    base, lora = read_json(res / "A_base.summary.json"), read_json(res / "C_lora.summary.json")
    log = read_json(res / "C_train_log.json")
    lora_rows = read_rows(res / "C_lora.jsonl")
    base_rows = read_rows(res / "A_base.jsonl") if (res / "A_base.jsonl").exists() else None
    n = schema["run"]["zero_shot_limit"]
    if base["n"] != n:
        sys.exit(f"A_base.summary.json covers {base['n']} rows, schema says zero_shot_limit {n}")
    same = same_rows(lora_rows, base_rows, schema, n)
    full_n = lora["n"]
    test_rows = read_rows(vdir / "data" / "test.jsonl")
    intro, sec = split_intro((vdir / "intro.md").read_text())
    system = test_rows[0]["messages"][0]["content"]
    narrative, answer = example(test_rows, lora_rows)

    scope = (f"**Same {n:,} test rows.** The base model was run on the first {n:,} test rows only, because its prompt "
             f"is long. The LoRA's stored answers on those same rows were scored again here" if full_n > n else
             f"**All {n:,} test rows.** Both models ran on the whole test set. The LoRA's stored answers were scored again here")
    results = f"""## Results

Both models ran with greedy decoding and thinking mode off. The base model was prompted with the field list, every allowed code and, where the data has them, short code descriptions. The adapter gets only the one-line system prompt it was trained with.

{scope}. Both columns come from the same scorer on the same rows. A field counts as right when its code matches the gold code. "Train-majority code" is the score of always answering the commonest training code.

{compare_table(schema, base, same)}

**LoRA on the whole test set, {full_n:,} rows.**{" This is the same set as above, with macro-F1 added." if full_n == n else ""}

{full_table(schema, lora)}

- Record exact match needs every field right at once, so it is far lower than the per-field scores.
- Macro-F1 averages over the codes present in the gold answers, so rare codes weigh as much as common ones.
"""
    lead = (f"On {n:,} held-out test narratives it gets {pct(same['record_exact_match'])} of records exactly right "
            f"and {pct(same['field_score_mean'])} mean field accuracy. The same base model, prompted with every allowed "
            f"code, gets {pct(base['record_exact_match'])} and {pct(base['field_score_mean'])}. "
            f"Training took {log['wall_time_s'] / 60:.0f} minutes on one {log['gpu']}.")
    parts = [front_matter(name, meta, lora, full_n),
             f"# Qwen3.5-9B {name} LoRA\n",
             intro + "\n\n" + lead + "\n\nTraining and evaluation code: [NovusEdge/finetune-lifeboat]"
             "(https://github.com/NovusEdge/finetune-lifeboat), in `verticals/`.\n",
             f"## Output\n\n{sec['Output']}\n", results,
             use_section(name, system, schema["run"]["max_new_tokens"], narrative, answer),
             training_section(root, log, schema),
             f"## Data\n\n{sec['Data preparation']}\n",
             f"## Limits\n\n{sec['Limits']}\n",
             f"## Data and licence\n\nThe adapter is released under Apache-2.0, the base model's licence.\n\n{sec['Data and licence']}\n"]
    return "\n".join(parts)


def main(name, root=HERE.parent, vroot=None):
    text = build(name, root, vroot)
    vdir = (vroot or root / "verticals") / name
    (vdir / "MODEL_CARD.md").write_text(text)
    (vdir / "adapter").mkdir(exist_ok=True)
    (vdir / "adapter" / "README.md").write_text(text)
    print(f"wrote {vdir / 'MODEL_CARD.md'} and {vdir / 'adapter' / 'README.md'}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in VERTICALS:
        sys.exit(f"usage: python3 -I verticals/card.py {{{'|'.join(VERTICALS)}}}")
    main(sys.argv[1])
