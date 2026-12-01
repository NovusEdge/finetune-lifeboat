import argparse
import os
import sys
from pathlib import Path

from . import capture, recover
from .api import ApiError, Client

DEFAULT_BASE = "https://api.openai.com/v1"


def build_parser():
    p = argparse.ArgumentParser(prog="ft-rescue", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--out", required=True, metavar="DIR")
        s.add_argument("--base-url", default=DEFAULT_BASE)
        s.add_argument("--api-key-env", default="OPENAI_API_KEY", metavar="VAR",
                       help="name of the environment variable holding the API key")

    r = sub.add_parser("recover", help="download training files of fine-tuning jobs")
    r.add_argument("--model", help="fine-tuned model name (ft:...)")
    r.add_argument("--all", action="store_true", help="recover every succeeded job in the account")
    common(r)

    c = sub.add_parser("capture", help="record a fine-tuned model's outputs as an evaluation baseline")
    c.add_argument("--model", required=True)
    c.add_argument("--input", action="append", required=True, metavar="FILE")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--samples", type=int, default=1)
    c.add_argument("--temperature", type=float, default=0)
    c.add_argument("--max-completion-tokens", type=int)
    c.add_argument("--logprobs", action="store_true",
                   help="also record top logprobs; off by default, see Terms in the README")
    c.add_argument("--top-logprobs", type=int, default=5)
    c.add_argument("--export-sft", action="store_true",
                   help="also write sft.jsonl from the outputs; see Terms in the README before using it")
    c.add_argument("--limit", type=int, help="use only the first N unique prompts")
    c.add_argument("--dry-run", action="store_true")
    common(c)
    return p


def _client(args):
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"ft-rescue: environment variable {args.api_key_env} is not set")
    return Client(args.base_url, key)


def cmd_recover(args):
    if not args.all and not args.model:
        sys.exit("ft-rescue: give --model or --all")
    n = recover.recover(_client(args), args.model, args.out, everything=args.all)
    print(f"{n} job(s) recovered")
    return 0 if n else 1


def cmd_capture(args):
    items, st = capture.read_inputs(args.input, args.samples, args.temperature)
    if args.limit is not None:
        items = items[:args.limit]
    done = {r.get("id") for r in capture.load_rows(Path(args.out) / "captures.jsonl")}
    todo = sum(i["id"] not in done for i in items)
    print(f"lines read: {st['lines']}, invalid skipped: {st['invalid']}, "
          f"duplicates: {st['duplicates']}, unique prompts: {len(items)}, already captured: {len(items) - todo}")
    if args.dry_run:
        print(f"estimated API calls: {todo} (each asks for {args.samples} sample(s); "
              f"{todo * args.samples} completions billed)")
        return 0
    s = capture.run(_client(args), args.model, items, args.out, workers=args.workers,
                    samples=args.samples, temperature=args.temperature,
                    max_completion_tokens=args.max_completion_tokens, top_logprobs=args.top_logprobs,
                    use_logprobs=args.logprobs, export_sft=args.export_sft)
    print(f"prompts: {s['read']}, captured now: {s['captured']}, skipped (already done): {s['skipped']}, "
          f"errors: {s['errors']}, prompt tokens: {s['prompt_tokens']}, completion tokens: {s['completion_tokens']}"
          + (f", sft examples: {s['sft_examples']}" if args.export_sft else ""))
    return 1 if s["errors"] else 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return {"recover": cmd_recover, "capture": cmd_capture}[args.cmd](args)
    except ApiError as e:
        print(f"ft-rescue: {e}", file=sys.stderr)
        return 1
