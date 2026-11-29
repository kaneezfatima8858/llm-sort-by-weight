"""A tiny fake Ollama server, used by the tests so they run without Ollama.

It answers the same endpoints the programs use (/api/chat, /api/version and
/api/tags). For /api/chat it reads the objects from the prompt and returns
them sorted by the reference weights in benchmark_items.json. Two model names
behave differently, to test error handling:

  "missing"  answers HTTP 404, like Ollama when a model is not downloaded
  "chatty"   answers in plain text instead of JSON
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_START = "lightest to heaviest: "


def _weights():
    with open(os.path.join(HERE, "benchmark_items.json"), encoding="utf-8") as handle:
        data = json.load(handle)
    weights = dict(data["benchmark_items"])
    weights.update(data["exercise_items"])
    return weights


class FakeOllama:
    """Start with `with FakeOllama() as server:` and use `server.url` as the host."""

    def __init__(self):
        self.requests = []  # every /api/chat payload received, for the tests to inspect
        weights = _weights()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, body):
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/version":
                    self._send(200, {"version": "0.0.0-fake"})
                elif self.path == "/api/tags":
                    self._send(200, {"models": [
                        {"name": "llama3.2:latest", "digest": "abc123def4567890",
                         "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M"}},
                        {"name": "chatty:latest", "digest": "", "details": {}},
                    ]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                owner.requests.append(payload)
                model = payload.get("model")
                if self.path != "/api/chat":
                    self._send(404, {"error": "not found"})
                    return
                if model == "missing":
                    self._send(404, {"error": f'model "{model}" not found, try pulling it first'})
                    return
                prompt = payload["messages"][-1]["content"]
                line = prompt.split(PROMPT_START, 1)[1].split("\n", 1)[0]
                objects = [name.strip() for name in line.split(",")]
                ordered = sorted(objects, key=lambda name: weights[name])
                if model == "chatty":
                    content = "Sure! From lightest to heaviest: " + ", ".join(ordered)
                else:
                    content = json.dumps({"objects": ordered})
                self._send(200, {"model": model, "done": True,
                                 "message": {"role": "assistant", "content": content}})

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
