import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ft_rescue import capture, cli

KEY = "sk-test-SECRET-key-12345"
MODEL = "ft:gpt-4o-mini:acme::abc"


class Stub:
    """Plays the OpenAI API on 127.0.0.1; behaviour is set per test."""

    def __init__(self):
        self.chat_calls = 0
        self.chat_bodies = []
        self.fail_first = []  # statuses to return before succeeding
        self.reject_logprobs = False
        self.jobs = []
        self.files = {}  # id -> (filename, bytes) ; missing -> 404 on content
        self.lock = threading.Lock()
        self.auth = set()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, headers=()):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stub.lock:
                    stub.auth.add(self.headers["Authorization"])
                    stub.chat_calls += 1
                    stub.chat_bodies.append(body)
                    if stub.fail_first:
                        return self.send(stub.fail_first.pop(0), {"error": {"message": "slow down"}},
                                         [("Retry-After", "0")])
                if stub.reject_logprobs and "logprobs" in body:
                    return self.send(400, {"error": {"message": "logprobs is not supported for this model"}})
                last = body["messages"][-1]["content"]
                n = body.get("n", 1)
                self.send(200, {
                    "model": body["model"],
                    "choices": [{"index": i, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": f"echo {last} #{i}"},
                                 "logprobs": {"content": []} if "logprobs" in body else None}
                                for i in range(n)],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3 * n},
                })

            def do_GET(self):
                path, _, query = self.path.partition("?")
                if path == "/fine_tuning/jobs":
                    q = dict(p.split("=") for p in query.split("&"))
                    ids = [j["id"] for j in stub.jobs]
                    start = ids.index(q["after"]) + 1 if "after" in q else 0
                    page = stub.jobs[start:start + 2]  # server-side page size of 2
                    return self.send(200, {"object": "list", "data": page,
                                           "has_more": start + 2 < len(stub.jobs)})
                parts = path.strip("/").split("/")
                if parts[0] == "files" and parts[1] in stub.files:
                    name, data = stub.files[parts[1]]
                    if len(parts) == 2:
                        return self.send(200, {"id": parts[1], "filename": name})
                    return self.send(200, data)
                self.send(404, {"error": {"message": f"No such file {KEY}"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def run_cli(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(list(argv))
    return code, buf.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.stub = Stub()
        self.addCleanup(self.stub.server.shutdown)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        env = {"OPENAI_API_KEY": KEY, "FT_RESCUE_BACKOFF": "0.001"}
        patcher = unittest.mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_input(self, lines, name="in.jsonl"):
        p = self.tmp / name
        p.write_text("\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines) + "\n")
        return str(p)

    def capture(self, inp, *extra):
        return run_cli("capture", "--model", MODEL, "--input", inp, "--out", str(self.tmp / "out"),
                       "--base-url", self.stub.url, *extra)

    def rows(self):
        return [json.loads(l) for l in (self.tmp / "out" / "captures.jsonl").read_text().splitlines()]


import unittest.mock  # noqa: E402


class FormatTests(unittest.TestCase):
    def test_detect_formats(self):
        u = {"role": "user", "content": "hi"}
        a = {"role": "assistant", "content": "yo"}
        msgs, tools, _, ref = capture.parse_line({"messages": [u, a], "tools": [{"type": "function"}]})
        self.assertEqual((msgs, ref), ([u], a))
        self.assertEqual(tools, [{"type": "function"}])
        msgs, tools, _, ref = capture.parse_line({"messages": [u]})
        self.assertEqual((msgs, tools, ref), ([u], None, None))
        tool = {"role": "tool", "content": "r", "tool_call_id": "1"}
        self.assertIsNone(capture.parse_line({"messages": [u, tool]})[3])
        msgs, _, _, ref = capture.parse_line({"prompt": "text"})
        self.assertEqual((msgs, ref), ([{"role": "user", "content": "text"}], None))
        for bad in ({"messages": []}, {"messages": [a]}, {"foo": 1}, [], {"messages": "x"}):
            self.assertIsNone(capture.parse_line(bad))

    def test_stable_ids(self):
        m = [{"role": "user", "content": "hi"}]
        self.assertEqual(capture.prompt_id(m, None, 1, 0), capture.prompt_id([{"content": "hi", "role": "user"}], [], 1, 0))
        self.assertEqual(capture.prompt_id(m, None, 1, 0), "35f77afeafe70168")
        self.assertNotEqual(capture.prompt_id(m, None, 1, 0), capture.prompt_id(m, None, 2, 0))
        self.assertEqual(len(capture.prompt_id(m, None, 1, 0)), 16)


class CaptureTests(Base):
    def test_resume_skips_done_and_dedupes(self):
        inp = self.write_input([{"prompt": "a"}, {"prompt": "b"}, {"prompt": "a"}, "not json", {"x": 1}])
        code, out = self.capture(inp)
        self.assertEqual(code, 0)
        self.assertEqual(self.stub.chat_calls, 2)
        self.assertIn("invalid skipped: 2", out)
        code, out = self.capture(inp)
        self.assertEqual(self.stub.chat_calls, 2)
        self.assertIn("captured now: 0, skipped (already done): 2", out)
        self.assertEqual(len(self.rows()), 2)

    def test_retry_after_429(self):
        self.stub.fail_first = [429, 503]
        code, _ = self.capture(self.write_input([{"prompt": "a"}]))
        self.assertEqual(code, 0)
        self.assertEqual(self.stub.chat_calls, 3)
        self.assertEqual(len(self.rows()), 1)

    def test_other_4xx_goes_to_errors(self):
        self.stub.fail_first = [401]
        code, _ = self.capture(self.write_input([{"prompt": "a"}]))
        self.assertEqual(code, 1)
        err = json.loads((self.tmp / "out" / "errors.jsonl").read_text())
        self.assertEqual(err["status"], 401)

    def test_logprobs_fallback(self):
        self.stub.reject_logprobs = True
        code, out = self.capture(self.write_input([{"prompt": "a"}, {"prompt": "b"}]), "--workers", "1", "--logprobs")
        self.assertEqual(code, 0)
        self.assertEqual(out.count("does not support logprobs"), 1)
        self.assertEqual(len(self.rows()), 2)
        self.assertTrue(all("logprobs" not in b for b in self.stub.chat_bodies[1:]))
        self.assertIn("logprobs", self.stub.chat_bodies[0])
        self.assertEqual(self.stub.chat_calls, 3)  # one rejected, then two good

    def test_sft_rebuild(self):
        u = {"role": "user", "content": "q"}
        inp = self.write_input([{"messages": [u, {"role": "assistant", "content": "ref"}]}])
        self.capture(inp, "--samples", "2", "--export-sft")
        self.assertEqual(self.rows()[0]["reference"]["content"], "ref")
        sft = [json.loads(l) for l in (self.tmp / "out" / "sft.jsonl").read_text().splitlines()]
        self.assertEqual(len(sft), 2)
        self.assertEqual(sft[0]["messages"][0], u)
        self.assertEqual(sft[1]["messages"][-1]["content"], "echo q #1")
        (self.tmp / "out" / "sft.jsonl").unlink()
        self.capture(inp, "--samples", "2", "--export-sft")
        self.assertEqual(len((self.tmp / "out" / "sft.jsonl").read_text().splitlines()), 2)

    def test_defaults_skip_logprobs_and_sft(self):
        code, _ = self.capture(self.write_input([{"prompt": "a"}]))
        self.assertEqual(code, 0)
        self.assertNotIn("logprobs", self.stub.chat_bodies[0])
        self.assertFalse((self.tmp / "out" / "sft.jsonl").exists())

    def test_dry_run_makes_no_calls(self):
        code, out = self.capture(self.write_input([{"prompt": "a"}, {"prompt": "b"}]), "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("estimated API calls: 2", out)
        self.assertEqual(self.stub.chat_calls, 0)

    def test_key_never_written(self):
        self.stub.fail_first = [400]  # error body path
        self.capture(self.write_input([{"prompt": "a"}, {"prompt": "b"}]))
        self.assertEqual(self.stub.auth, {"Bearer " + KEY})
        for p in (self.tmp / "out").iterdir():
            self.assertNotIn(KEY, p.read_text())


class RecoverTests(Base):
    def test_recover_across_pages(self):
        self.stub.jobs = [
            {"id": f"ftjob-{i}", "status": "succeeded", "fine_tuned_model": f"ft:x:{i}",
             "training_file": f"file-t{i}", "validation_file": None, "result_files": []}
            for i in range(3)
        ]
        self.stub.jobs.append({"id": "ftjob-3", "status": "succeeded", "fine_tuned_model": MODEL,
                               "training_file": "file-train", "validation_file": "file-val",
                               "result_files": ["file-res", "file-gone"]})
        self.stub.files = {"file-train": ("train.jsonl", b'{"a":1}\n'), "file-val": ("val.jsonl", b"v"),
                           "file-res": ("step_metrics.csv", b"step\n1\n")}
        out = self.tmp / "rec"
        code, _ = run_cli("recover", "--model", MODEL, "--out", str(out), "--base-url", self.stub.url)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((out / "job.json").read_text())["id"], "ftjob-3")
        self.assertEqual((out / "files" / "file-train-train.jsonl").read_bytes(), b'{"a":1}\n')
        self.assertTrue((out / "files" / "file-val-val.jsonl").exists())
        self.assertTrue((out / "files" / "file-res-step_metrics.csv").exists())
        err = json.loads((out / "errors.jsonl").read_text())
        self.assertEqual((err["file_id"], err["status"]), ("file-gone", 404))
        for p in out.rglob("*"):
            if p.is_file():
                self.assertNotIn(KEY.encode(), p.read_bytes())

    def test_recover_all(self):
        self.stub.jobs = [
            {"id": "j1", "status": "succeeded", "fine_tuned_model": "ft:a:b::c", "training_file": "f1"},
            {"id": "j2", "status": "failed", "fine_tuned_model": None, "training_file": "f2"},
        ]
        self.stub.files = {"f1": ("t.jsonl", b"x")}
        out = self.tmp / "all"
        run_cli("recover", "--all", "--out", str(out), "--base-url", self.stub.url)
        self.assertTrue((out / "ft_a_b__c" / "files" / "f1-t.jsonl").exists())
        self.assertEqual([p.name for p in out.iterdir()], ["ft_a_b__c"])


if __name__ == "__main__":
    unittest.main()
