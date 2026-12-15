"""Live demo: watch llm.py hit errors, back off, and recover.

Starts a local fake OpenRouter server that misbehaves on purpose, then calls
llm.chat() against it. Run:

    python demo_recovery.py          # local fault-injection scenarios
    python demo_recovery.py --live   # also make one real call using your .env key
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["NO_PROXY"] = "127.0.0.1,localhost"  # don't route the mock through a corp proxy

import llm  # noqa: E402  (after NO_PROXY)

# Each scenario: list of faults served in order; once exhausted, requests succeed.
# "down" never succeeds.
SCENARIOS = {
    "rate_limit": ["429", "429", "429"],
    "network": ["drop", "drop", "drop"],
    "timeout": ["hang", "hang"],
    "mixed": ["429", "drop", "hang", "503"],
    "down": ["503"] * 100,
}
state: dict[str, list[str]] = {}
lock = threading.Lock()

OK_BODY = {
    "model": "mock/model",
    "choices": [{"message": {"role": "assistant", "content": "Hello! (served by the mock server)"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence default logging
        pass

    def _send(self, code, body, headers=None):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        name = self.path.strip("/")
        with lock:
            fault = state[name].pop(0) if state[name] else None
        try:
            if fault == "429":
                self._send(429, {"error": {"message": "Rate limit exceeded", "code": 429}}, {"Retry-After": "1"})
            elif fault == "503":
                self._send(503, {"error": {"message": "Service unavailable", "code": 503}})
            elif fault == "drop":
                self.connection.close()  # abrupt close, no response: simulates network failure
                self.close_connection = True
            elif fault == "hang":
                time.sleep(3)  # longer than the client timeout
            else:
                self._send(200, OK_BODY)
        except OSError:
            pass


def banner(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}", flush=True)


def run(name, title, **kwargs):
    banner(f"{title}")
    state[name] = list(SCENARIOS[name])
    start = time.time()
    try:
        r = llm.chat("Say hello", url=f"http://127.0.0.1:{PORT}/{name}", api_key="demo", **kwargs)
        print(f"\n  RECOVERED after {time.time() - start:.1f}s -> {r.content!r}", flush=True)
    except llm.LLMError as e:
        print(f"\n  FAILED after {time.time() - start:.1f}s -> {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    PORT = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    run("rate_limit", "1) RATE LIMITS: server returns HTTP 429 three times (honors Retry-After)", base_delay=0.5)
    run("network", "2) INTERMITTENT NETWORK: connection dropped three times", base_delay=0.5)
    run("timeout", "3) TIMEOUTS: server hangs twice, client timeout = 1s", base_delay=0.5, timeout=1)
    run("mixed", "4) EVERYTHING AT ONCE: 429 -> dropped -> timeout -> 503 -> success", base_delay=0.5, timeout=1)
    run("down", "5) PERMANENT OUTAGE: always 503, retries exhausted -> ends in error", base_delay=0.2, max_retries=3)

    if "--live" in sys.argv:
        banner("6) LIVE: real OpenRouter call with the key from .env")
        try:
            r = llm.chat("Say hello in one sentence.")
            print(f"\n  OK -> {r.content!r}")
        except llm.LLMError as e:
            print(f"\n  FAILED -> {type(e).__name__}: {e}")

    banner("Done")
