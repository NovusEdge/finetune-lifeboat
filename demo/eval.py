"""Greedy eval of label or JSON-record replies. No --adapter means the base model prompted zero-shot with the
label list, or with the field list and codes from --schema."""
import argparse
import inspect
import json
import pathlib
import time

import modeling  # first: it imports unsloth before transformers
import metrics

import torch


def zero_shot(messages, labels):
    system = messages[0]["content"] + "\nValid labels, one per line:\n" + "\n".join(labels)
    return [{"role": "system", "content": system}] + messages[1:]


def zero_shot_json(messages, schema):
    lines = ["Reply with one JSON object and nothing else. Fields:"]
    for name, spec in schema["fields"].items():
        kind = "a list of codes" if spec["multi"] else "one code"
        lines.append(f'\n"{name}": {kind}. {spec.get("description", "")}'.rstrip() + " Allowed codes:")
        names = spec.get("names", {})
        lines += [f"{c}: {names[c]}" if c in names else c for c in spec["codes"]]
        if "Other" in spec["codes"]:
            lines.append('Use "Other" when none of the listed codes fits.')
    return [{"role": "system", "content": messages[0]["content"] + "\n" + "\n".join(lines)}] + messages[1:]


def build_trie(tok, texts, labels):
    # Tokenised after a real prompt, so the ids match the ones the model emits in that position.
    n = len(tok(texts[0], add_special_tokens=False)["input_ids"])
    ids = [tok(texts[0] + l, add_special_tokens=False)["input_ids"][n:] for l in labels]
    return metrics.label_trie(ids, tok.convert_tokens_to_ids("<|im_end|>"))


def accepts_logits_to_keep(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return any("logits_to_keep" in inspect.signature(m.forward).parameters for m in (model, base))


@torch.no_grad()
def generate(model, tok, texts, batch_size, max_new, trie=None, max_batch_tokens=16000):
    """Yield (decoded text, confidence) per prompt. Confidence is the product of the label tokens' probabilities.

    With a trie, decoding can only produce a label, and confidence is renormalised over the allowed tokens."""
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.pad_token_id}
    lengths = [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]
    results = [None] * len(texts)
    # Without it the prefill computes full-vocabulary logits for every prompt position.
    extra = {"logits_to_keep": 1} if accepts_logits_to_keep(model) else {}
    for idx in metrics.token_batches(lengths, max_batch_tokens, batch_size):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        n = enc["input_ids"].shape[1]
        kw = dict(extra)
        if trie:
            # Rows that already ended get pad until the rest of the batch finishes.
            kw.update(prefix_allowed_tokens_fn=lambda _, ids: trie.get(tuple(ids[n:].tolist()), [tok.pad_token_id]),
                      output_scores=True)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, output_logits=True, return_dict_in_generate=True,
                             pad_token_id=tok.pad_token_id, **kw)
        gen = out.sequences[:, n:]
        steps = out.scores if trie else out.logits
        # One [batch, vocab] softmax alive at a time; stacking all steps costs steps x 1 MB per row.
        tok_p = torch.stack([torch.softmax(l.float(), -1).gather(1, gen[:, i:i + 1]).squeeze(1)
                             for i, l in enumerate(steps)], 1)
        del out, steps
        for row, i in enumerate(idx):
            ids, conf = [], 1.0
            for t, p in zip(gen[row].tolist(), tok_p[row].tolist()):
                if t in stop:
                    break
                ids.append(t)
                conf *= p
            results[i] = (tok.decode(ids, skip_special_tokens=True), conf)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, help="per-example jsonl; the summary goes to <out stem>.summary.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-batch-tokens", type=int, default=16000,
                    help="a batch holds prompts while batch size x longest prompt <= this")
    ap.add_argument("--limit", type=int, help="evaluate only the first N test rows")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--backend", choices=["unsloth", "hf"], default="unsloth")
    ap.add_argument("--constrain", action="store_true", help="restrict decoding to the label set")
    ap.add_argument("--labels", default=str(pathlib.Path(__file__).parent / "data" / "labels.json"))
    ap.add_argument("--schema", help="schema.json of a JSON-record job; replaces --labels")
    ap.add_argument("--max-seq", type=int, default=modeling.MAX_SEQ)
    args = ap.parse_args()
    if args.schema and args.constrain:
        ap.error("--constrain works on label jobs only")

    schema = json.loads(pathlib.Path(args.schema).read_text()) if args.schema else None
    labels = None if schema else json.loads(pathlib.Path(args.labels).read_text())
    rows = metrics.load_chat(args.test)[:args.limit]
    gold = [r["messages"][-1]["content"] for r in rows]

    modeling.MAX_SEQ = args.max_seq
    start = time.time()
    model, tok = modeling.load(args.base, args.backend)
    tok.padding_side = "left"
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    if args.backend == "unsloth":
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
    model.eval()

    prompts = [r["messages"][:-1] for r in rows]
    if not args.adapter:
        prompts = [zero_shot_json(m, schema) if schema else zero_shot(m, labels) for m in prompts]
    texts = [modeling.prompt_text(tok, m) for m in prompts]

    t0 = time.time()
    trie = build_trie(tok, texts, labels) if args.constrain else None
    outs = generate(model, tok, texts, args.batch_size, args.max_new_tokens, trie, args.max_batch_tokens)
    gen_s = time.time() - t0

    inputs = [r["messages"][1]["content"] for r in rows]
    if schema:
        records, scores = metrics.score_json(inputs, gold, outs, schema)
    else:
        records, scores = metrics.score(inputs, gold, outs, labels)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = {
        "base": args.base, "adapter": args.adapter, "constrained": args.constrain, "n": len(rows), **scores,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30, "examples_per_second": len(rows) / gen_s,
        "wall_time_s": round(time.time() - start, 1), "gpu": torch.cuda.get_device_name(0)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
