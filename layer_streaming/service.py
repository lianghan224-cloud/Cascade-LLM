"""Minimal SSE gateway over the existing batch scheduler contract."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Queue
from threading import RLock

from .chat import SamplingConfig


def sse_event(event, value):
    return ("event: {}\ndata: {}\n\n".format(
        event, json.dumps(value, separators=(",", ":")),
    )).encode("utf-8")


class StreamingBatchService:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.streams = {}
        self.completed = set()
        self.lock = RLock()

    def submit(self, request_id, prompt_tokens, **kwargs):
        with self.lock:
            if request_id in self.streams:
                raise ValueError("duplicate stream request ID")
            request = self.scheduler.submit(request_id, prompt_tokens, **kwargs)
            self.streams[request_id] = Queue()
            return request

    def cancel(self, request_id):
        with self.lock:
            if request_id in self.streams:
                self.scheduler.cancel(request_id)
                self.streams[request_id].put(("done", {"status": "cancelled"}))

    def pump(self):
        with self.lock:
            try:
                result = self.scheduler.step()
            except Exception as error:
                for request_id, queue in self.streams.items():
                    queue.put(("error", {"error": str(error)}))
                    self.completed.add(request_id)
                    self.scheduler.cancel(request_id)
                return
            emitted = getattr(result, "emitted", result)
            failures = getattr(result, "failures", {})
            for request_id, token in emitted.items():
                queue = self.streams.get(request_id)
                if queue is not None and token is not None:
                    queue.put(("token", {"request_id": request_id, "token_id": token}))
            for request_id, queue in self.streams.items():
                if request_id in self.completed:
                    continue
                owner = getattr(self.scheduler, "owners", {}).get(request_id)
                if owner in failures:
                    queue.put(("error", {"error": str(failures[owner])}))
                    self.completed.add(request_id)
                    continue
                request = getattr(self.scheduler, "requests", {}).get(request_id)
                if request is None and owner is not None:
                    request = self.scheduler.replicas[owner].requests.get(request_id)
                if request is not None and request.status in {"finished", "cancelled"}:
                    queue.put(("done", {"status": request.status}))
                    self.completed.add(request_id)

    def stream(self, request_id):
        queue = self.streams[request_id]
        terminal = False
        try:
            while True:
                try:
                    event, value = queue.get_nowait()
                except Empty:
                    self.pump()
                    try:
                        event, value = queue.get(timeout=0.01)
                    except Empty:
                        continue
                yield sse_event(event, value)
                if event in {"done", "error"}:
                    terminal = True
                    break
        finally:
            if not terminal:
                self.cancel(request_id)
            with self.lock:
                self.streams.pop(request_id, None)
                self.completed.discard(request_id)


def make_http_server(service, host="127.0.0.1", port=0):
    """Create a local token-ID SSE endpoint; caller owns server lifetime."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            if self.path != "/v1/generate":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("request body size must be 1..65536 bytes")
                body = json.loads(self.rfile.read(size))
                request_id = int(body["request_id"])
                prompt = body["prompt_tokens"]
                if not isinstance(prompt, list):
                    raise ValueError("prompt_tokens must be a list")
                sampling = SamplingConfig(**body.get("sampling", {})).validate()
                service.submit(
                    request_id, prompt, sampling=sampling,
                    eos_token_ids=body.get("eos_token_ids", ()),
                    seed=int(body.get("seed", 0)),
                )
            except (KeyError, TypeError, ValueError, RuntimeError) as error:
                payload = json.dumps({"error": str(error)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            stream = service.stream(request_id)
            try:
                for event in stream:
                    self.wfile.write(event)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                stream.close()
                self.close_connection = True

    return ThreadingHTTPServer((host, port), Handler)
