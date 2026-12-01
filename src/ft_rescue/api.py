import json
import os
import random
import time
import urllib.error
import urllib.request

RETRY_STATUS = {429, 500, 502, 503, 504}


class ApiError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class Client:
    def __init__(self, base_url, api_key, max_attempts=8, backoff=None, timeout=600):
        self.base_url = base_url.rstrip("/")
        self._key = api_key
        self.max_attempts = max_attempts
        # FT_RESCUE_BACKOFF lets tests shrink the wait.
        self.backoff = float(os.environ.get("FT_RESCUE_BACKOFF", 1.0)) if backoff is None else backoff
        self.timeout = timeout

    def _redact(self, text):
        # Error bodies can echo a key fragment; never let one reach a file.
        return text.replace(self._key, "[redacted]") if self._key else text

    def _sleep(self, attempt, retry_after):
        wait = self.backoff * 2**attempt * random.uniform(0.5, 1.0)
        if retry_after is not None:
            wait = max(wait, retry_after)
        time.sleep(min(wait, 60))

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        last = None
        for attempt in range(self.max_attempts):
            req = urllib.request.Request(self.base_url + path, data=data, method=method)
            req.add_header("Authorization", "Bearer " + self._key)
            if data is not None:
                req.add_header("Content-Type", "application/json")
            retry_after = None
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                text = self._redact(e.read().decode("utf-8", "replace"))
                e.close()
                last = ApiError(e.code, text)
                if e.code not in RETRY_STATUS:
                    raise last from None
                try:
                    retry_after = float(e.headers.get("Retry-After"))
                except (TypeError, ValueError):
                    pass
            except (urllib.error.URLError, OSError) as e:
                last = ApiError(0, self._redact(f"{type(e).__name__}: {e}"))
            if attempt < self.max_attempts - 1:
                self._sleep(attempt, retry_after)
        raise last

    def json(self, method, path, body=None):
        return json.loads(self.request(method, path, body))
