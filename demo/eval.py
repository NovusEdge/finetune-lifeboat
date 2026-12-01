"""Greedy classification eval. No --adapter means the base model prompted zero-shot with the label list."""
import argparse
import json
import pathlib
import time

import modeling  # first: it imports unsloth before transformers
import metrics

import torch


def zero_shot(messages, labels):
    system = messages[0]["content"] + "\nValid labels, one per line:\n" + "\n".join(labels)
    return [{"role": "system", "content": system}] + messages[1:]


def build_trie(tok, texts, labels):
    # Tokenised after a real prompt, so the ids match the ones the model emits in that position.
    n = len(tok(texts[0], add_special_tokens=False)["input_ids"])
    ids = [tok(texts[0] + l, add_special_tokens=False)["input_ids"][n:] for l in labels]
    return metrics.label_trie(ids, tok.convert_tokens_to_ids("<|im_end|>"))


@torch.no_grad()
def generate(model, tok, texts, batch_size, max_new, trie=None):
    """Yield (decoded text, confidence) per prompt. Confidence is the product of the label tokens' probabilities.

    With a trie, decoding can only produce a label, and confidence is renormalised over the allowed tokens."""
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.pad_token_id}
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        n = enc["input_ids"].shape[1]
        kw = {}
        if trie:
            # Rows that already ended get pad until the rest of the batch finishes.
            kw = {"prefix_allowed_tokens_fn": lambda _, ids: trie.get(tuple(ids[n:].tolist()), [tok.pad_token_id]),
                  "output_scores": True}
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, output_logits=True, return_dict_in_generate=True,
                             pad_token_id=tok.pad_token_id, **kw)
        gen = out.sequences[:, n:]
        steps = out.scores if trie else out.logits
        probs = torch.stack([torch.softmax(l.float(), -1) for l in steps], 1)  # [B, steps, V]
        tok_p = probs.gather(2, gen.unsqueeze(-1)).squeeze(-1)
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
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--backend", choices=["unsloth", "hf"], default="unsloth")
    ap.add_argument("--constrain", action="store_true", help="restrict decoding to the label set")
    args = ap.parse_args()

    labels = json.loads((pathlib.Path(__file__).parent / "data" / "labels.json").read_text())
    rows = metrics.load_chat(args.test)
    gold = [r["messages"][-1]["content"] for r in rows]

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
        prompts = [zero_shot(m, labels) for m in prompts]
    texts = [modeling.prompt_text(tok, m) for m in prompts]

    t0 = time.time()
    trie = build_trie(tok, texts, labels) if args.constrain else None
    outs = generate(model, tok, texts, args.batch_size, args.max_new_tokens, trie)
    gen_s = time.time() - t0

    records, scores = metrics.score([r["messages"][1]["content"] for r in rows], gold, outs, labels)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = {
        "base": args.base, "adapter": args.adapter, "constrained": args.constrain, "n": len(rows), **scores,
        "examples_per_second": len(rows) / gen_s,
        "wall_time_s": round(time.time() - start, 1), "gpu": torch.cuda.get_device_name(0)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
