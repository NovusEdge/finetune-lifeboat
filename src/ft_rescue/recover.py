import json
import os
from pathlib import Path

from .api import ApiError


def list_jobs(client):
    after = None
    while True:
        path = "/fine_tuning/jobs?limit=100" + (f"&after={after}" if after else "")
        page = client.json("GET", path)
        data = page.get("data", [])
        yield from data
        if not page.get("has_more") or not data:
            return
        after = data[-1]["id"]


def _log_error(out, **row):
    with open(out / "errors.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _download(client, file_id, out):
    try:
        meta = client.json("GET", f"/files/{file_id}")
        name = os.path.basename(meta.get("filename") or "") or "file"
        content = client.request("GET", f"/files/{file_id}/content")
    except ApiError as e:
        if 400 <= e.status < 500:
            _log_error(out, file_id=file_id, status=e.status, error=e.body)
            print(f"  {file_id}: HTTP {e.status}, recorded in errors.jsonl")
            return False
        raise
    dest = out / "files" / f"{file_id}-{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    print(f"  {dest} ({len(content)} bytes)")
    return True


def recover_job(client, job, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    ids = [job.get("training_file"), job.get("validation_file"), *(job.get("result_files") or [])]
    print(f"{job['id']} -> {out}")
    return sum(_download(client, i, out) for i in ids if i)


def recover(client, model, out, everything=False):
    out = Path(out)
    if everything:
        jobs = [j for j in list_jobs(client) if j.get("status") == "succeeded" and j.get("fine_tuned_model")]
        for j in jobs:
            recover_job(client, j, out / j["fine_tuned_model"].replace(":", "_"))
        return len(jobs)
    jobs = [j for j in list_jobs(client) if j.get("fine_tuned_model") == model]
    if len(jobs) == 1:
        recover_job(client, jobs[0], out)
    else:
        for j in jobs:
            recover_job(client, j, out / j["id"])
    return len(jobs)
