import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .api import ApiError


def prompt_id(messages, tools, samples, temperature):
    key = {"messages": messages, "tools": tools or None, "samples": samples, "temperature": temperature}
    blob = json.dumps(key, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def parse_line(obj):
    """Return (messages, tools, parallel_tool_calls, reference) or None if invalid."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("prompt"), str) and "messages" not in obj:
        return [{"role": "user", "content": obj["prompt"]}], None, None, None
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or not all(isinstance(m, dict) and "role" in m for m in msgs):
        return None
    reference = None
    if msgs and msgs[-1]["role"] == "assistant":
        msgs, reference = msgs[:-1], msgs[-1]
    if not msgs:
        return None
    return msgs, obj.get("tools") or None, obj.get("parallel_tool_calls"), reference


def read_inputs(paths, samples, temperature):
    """Return (items, stats). Items are unique by id, in input order."""
    items, seen = [], set()
    stats = {"lines": 0, "invalid": 0, "duplicates": 0}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                stats["lines"] += 1
                try:
                    parsed = parse_line(json.loads(line))
                except json.JSONDecodeError:
                    parsed = None
                if parsed is None:
                    stats["invalid"] += 1
                    continue
                msgs, tools, ptc, ref = parsed
                pid = prompt_id(msgs, tools, samples, temperature)
                if pid in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(pid)
                items.append({"id": pid, "source": f"{p}:{n}", "messages": msgs, "tools": tools,
                              "parallel_tool_calls": ptc, "reference": ref})
    return items, stats


def load_rows(path):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # torn last line from a crash; that prompt is simply recaptured
    return rows


def build_sft(out):
    out = Path(out)
    n = 0
    with open(out / "sft.jsonl", "w", encoding="utf-8") as f:
        for row in load_rows(out / "captures.jsonl"):
            req = row["request"]
            for c in row["choices"]:
                # Truncated or filtered completions would teach the wrong thing.
                if c.get("finish_reason") in ("length", "content_filter"):
                    continue
                m = {k: v for k, v in c["message"].items() if k in ("role", "content", "tool_calls")}
                if not m.get("content") and not m.get("tool_calls"):
                    continue
                ex = {"messages": req["messages"] + [m]}
                if req.get("tools"):
                    ex["tools"] = req["tools"]
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                n += 1
    return n


def _is_logprobs_400(e):
    return e.status == 400 and "logprobs" in e.body.lower()


def run(client, model, items, out, workers=4, samples=1, temperature=0.0,
        max_completion_tokens=None, top_logprobs=5, use_logprobs=False, export_sft=False, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cap_path = out / "captures.jsonl"
    done = {r.get("id") for r in load_rows(cap_path)}
    todo = [i for i in items if i["id"] not in done]
    stats = {"read": len(items), "captured": 0, "skipped": len(items) - len(todo), "errors": 0,
             "prompt_tokens": 0, "completion_tokens": 0}
    state = {"logprobs": use_logprobs}
    lock = threading.Lock()

    needs_nl = cap_path.exists() and cap_path.stat().st_size > 0 and not cap_path.read_bytes().endswith(b"\n")
    cap_f = open(cap_path, "a", encoding="utf-8")
    err_f = open(out / "errors.jsonl", "a", encoding="utf-8")
    if needs_nl:
        cap_f.write("\n")

    def request_body(item):
        body = {"model": model, "messages": item["messages"], "temperature": temperature}
        if item["tools"]:
            body["tools"] = item["tools"]
            if item["parallel_tool_calls"] is not None:
                body["parallel_tool_calls"] = item["parallel_tool_calls"]
        if samples > 1:  # newer models reject an explicit n, even n=1
            body["n"] = samples
        if max_completion_tokens:
            body["max_completion_tokens"] = max_completion_tokens
        if state["logprobs"]:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        return body

    def work(item):
        try:
            while True:
                try:
                    resp = client.json("POST", "/chat/completions", request_body(item))
                    break
                except ApiError as e:
                    if state["logprobs"] and _is_logprobs_400(e):
                        with lock:
                            if state["logprobs"]:
                                state["logprobs"] = False
                                log("notice: model does not support logprobs; continuing without them")
                        continue
                    raise
        except ApiError as e:
            with lock:
                stats["errors"] += 1
                err_f.write(json.dumps({"id": item["id"], "source": item["source"],
                                        "status": e.status, "error": e.body}) + "\n")
                err_f.flush()
            return
        row = {
            "id": item["id"], "source": item["source"],
            "request": {"messages": item["messages"], "tools": item["tools"]},
            "reference": item["reference"],
            "choices": [{"message": c.get("message"), "finish_reason": c.get("finish_reason"),
                         "logprobs": c.get("logprobs")} for c in resp.get("choices", [])],
            "model": resp.get("model"), "usage": resp.get("usage"),
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        usage = resp.get("usage") or {}
        with lock:
            cap_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            cap_f.flush()
            stats["captured"] += 1
            stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            stats["completion_tokens"] += usage.get("completion_tokens", 0)

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, todo))
    finally:
        cap_f.close()
        err_f.close()
    stats["sft_examples"] = build_sft(out) if export_sft else None
    return stats
