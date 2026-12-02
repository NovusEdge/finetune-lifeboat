# finetune-lifeboat

Get a fine-tuned OpenAI model's work out before OpenAI shuts it down, and replace it with a model you own.

The `ft-rescue` CLI does two jobs, both on your machine with your own OpenAI API key:

1. `recover`: download the training, validation and result files of your fine-tuning jobs.
2. `capture`: send your prompts to your live fine-tuned model and save its answers, as the baseline a replacement model must match.

## Deadline

OpenAI stops new self-serve fine-tuning jobs on 15 Dec 2026. Fine-tunes on GPT-4o, 4o mini, 4.1 and 4.1 mini shut down on 14 Jan 2027, together with their base models. Weights cannot be downloaded, so your training files and a baseline of the model's answers have to be saved before then.

## Demo

`demo/` shows the replacement step on BANKING77, a 77-intent banking classifier: Qwen3.5-9B with a LoRA trained only on human labels. On the 3,080-message test set:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Qwen3.5-9B, prompted with the label list | 72.1% | 0.707 |
| + LoRA on 1,001 labelled examples | 87.7% | 0.883 |
| + LoRA on 9,772 labelled examples | 94.5% | 0.946 |

The larger run trained in 11 minutes on one spot A100. That adapter is on Hugging Face as [NovusEdge/Qwen3.5-9B-banking77-LoRA](https://huggingface.co/NovusEdge/Qwen3.5-9B-banking77-LoRA). `demo/README.md` covers the setup, and `infra/` holds the Pulumi stack for the GPU VM.

## Vertical models

`verticals/` turns incident narratives into JSON records of codes with the same recipe: a LoRA on Qwen3.5-9B, trained on the agency's own coding. The table compares each adapter with the base model prompted with every allowed code, on the same test rows. Record exact match needs every field right at once. `verticals/README.md` has the steps to reproduce them.

| Model | Task | Record exact match, base | Record exact match, LoRA | Mean field accuracy, base | Mean field accuracy, LoRA | Test rows |
|---|---|---|---|---|---|---|
| [NovusEdge/Qwen3.5-9B-ntsb-LoRA](https://huggingface.co/NovusEdge/Qwen3.5-9B-ntsb-LoRA) | NTSB aviation accident narrative to 7 codes | 1.7% | 17.5% | 55.1% | 73.7% | 600 |
| [NovusEdge/Qwen3.5-9B-osha-LoRA](https://huggingface.co/NovusEdge/Qwen3.5-9B-osha-LoRA) | OSHA severe injury report to 5 codes | 12.0% | 58.2% | 64.1% | 88.0% | 500 |
| [NovusEdge/Qwen3.5-9B-msha-LoRA](https://huggingface.co/NovusEdge/Qwen3.5-9B-msha-LoRA) | MSHA mine accident report to 6 codes | 1.6% | 23.0% | 47.9% | 73.0% | 500 |

The data is published by NTSB and the US Department of Labor; [verticals/README.md](verticals/README.md) covers its sources and terms. These projects are not made, reviewed or endorsed by NTSB, OSHA or MSHA.

## Terms

Read OpenAI's Services Agreement and Usage Policies yourself; this is not legal advice. As of 1 Dec 2026:

- Your training files are your Input, so training your own model on them is not restricted, unless their rows were themselves written by an OpenAI model.
- Using the fine-tune's answers to compare a replacement against it is allowed ("model evaluation and benchmarking"). Using them to pick checkpoints or filter training data counts as preparing training material.
- Training a model that replaces an OpenAI model on its answers is prohibited, also when someone does it for you. The Services Agreement's Permitted Exception allows it only for models "primarily intended to categorize, classify, or organize data" that you do not distribute or sell. `--export-sft` writes `sft.jsonl` for that case only.
- Bulk logprob capture can read as model extraction, which the Permitted Exception does not cover, so `--logprobs` is off by default.
- Keep your API key yourself. The Services Agreement bars sharing it with a third party, which is why this tool runs on your machine.

## Use

Standard library only, nothing to install. Python 3.10 or newer.

```sh
export OPENAI_API_KEY=sk-...        # or pass --api-key-env OTHER_VAR

# from a checkout
PYTHONPATH=src python -m ft_rescue recover --model ft:gpt-4o-mini-2024-07-18:acme::abc123 --out rescue/
# or without cloning
uvx --from git+https://github.com/NovusEdge/finetune-lifeboat ft-rescue recover --model ft:... --out rescue/
```

`recover --all --out DIR` recovers every succeeded job in the account.

```sh
ft-rescue capture --model ft:... --input prompts.jsonl --input more.jsonl --out capture/ --dry-run
ft-rescue capture --model ft:... --input prompts.jsonl --out capture/ --samples 2 --workers 4
```

Run `--dry-run` first: it parses the inputs, reports counts and the number of API calls, and makes no network call.

Input lines, auto-detected per line:

- `{"messages": [...], "tools": [...]}` ending in an assistant message: your fine-tuning format. The messages before it are the prompt. The assistant message is kept as `reference`.
- `{"messages": [...]}` ending in a user or tool message: used as is.
- `{"prompt": "text"}`: one user message.

Bad lines are counted and skipped. Identical prompts are captured once.

## Output

`recover` writes `job.json` (the full job object), `files/<file-id>-<filename>`, and `errors.jsonl` for files that failed with a 4xx. With several jobs on one model, each goes in `DIR/<job-id>/`.

`capture` writes:

- `captures.jsonl`: append-only, one line per prompt: request, reference, every choice with `finish_reason` (and `logprobs` with `--logprobs`), usage, timestamp.
- `sft.jsonl`, only with `--export-sft`: rebuilt on every run, one chat-format training example per choice. Choices that ended with `length` or `content_filter` are left out. See Terms first.
- `errors.jsonl`: prompts that failed, with the status and the API's message.

A prompt's id hashes the messages, tools, `--samples` and `--temperature`. Rerunning skips ids already in `captures.jsonl`, so a rerun never repeats a paid call. Changing samples or temperature makes new ids on purpose.

## Cost

Capture makes one paid call per prompt, and each call asks for `--samples` completions, so you pay for prompt tokens once and completion tokens per sample. Fine-tuned model prices apply. Retries after 429 or 5xx can add calls that OpenAI did bill. The key is read from the environment and never printed or written; error text is scrubbed of it.

## Not confirmed

Checked against developers.openai.com on 2026-12-01. Not confirmed there:

- The Files `/content` page does not say whether fine-tune files can be downloaded. OpenAI may refuse downloads of some files (for example files uploaded with an older purpose). `recover` records a 4xx in `errors.jsonl` and carries on, so you can see which files were blocked.
- `n` is sent only when `--samples` is above 1, because the docs say newer models reject an explicit `n`. Whether a fine-tune on a given base accepts `n > 1` is untested here.
- Logprobs fallback triggers on a 400 whose message contains "logprobs". The exact wording OpenAI uses was not checked.
- Tested only against a local stub, not the live API.

## Tests

```sh
PYTHONPATH=src python3 -m unittest -v
```

Apache-2.0.
