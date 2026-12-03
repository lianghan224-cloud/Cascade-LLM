"""Minimal SSE gateway over the existing batch scheduler contract."""

import json
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Full, Queue
from threading import Event, RLock, Thread, current_thread
from time import perf_counter

from .chat import SamplingConfig


def sse_event(event, value):
    return ("event: {}\ndata: {}\n\n".format(
        event, json.dumps(value, separators=(",", ":")),
    )).encode("utf-8")


class StreamingBatchService:
    """Request IDs increase for this service lifetime, so late cancels cannot hit a new request."""

    def __init__(self, scheduler, tokenizer=None, *, max_pending_events=256,
                 timing=None, timing_sink=None):
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.streams = {}
        self.generated = {}
        self.completed = set()
        self.cleanup_errors = deque(maxlen=64)
        self.last_request_id = None
        self.timing = timing
        self.timing_sink = timing_sink
        self.request_timings = {}
        self.completed_timings = deque(maxlen=64)
        self.token_counts = {}
        self.lock = RLock()
        self.max_pending_events = int(max_pending_events)
        if self.max_pending_events < 2:
            raise ValueError("max_pending_events must be at least two")
        self._pump_thread = None
        self._stop = Event()
        self._wake = Event()

    def submit(self, request_id, prompt_tokens, **kwargs):
        with self.lock:
            request_start_seconds = kwargs.pop("request_start_seconds", None)
            request_id = int(request_id)
            if self.last_request_id is not None and request_id <= self.last_request_id:
                raise ValueError("stream request IDs must increase within one service instance")
            if request_id in self.streams:
                raise ValueError("duplicate stream request ID")
            request = self.scheduler.submit(request_id, prompt_tokens, **kwargs)
            self.last_request_id = request_id
            self.streams[request_id] = Queue(maxsize=self.max_pending_events)
            self.generated[request_id] = []
            self.token_counts[request_id] = 0
            if self.timing is not None:
                self.request_timings[request_id] = self.timing.request(
                    start_at=request_start_seconds,
                    scope=("http_to_service_queue" if request_start_seconds is not None
                           else "service_submit"))
            self._wake.set()
            return request

    def _enqueue(self, request_id, event, value):
        queue = self.streams.get(request_id)
        if queue is None:
            return
        try:
            queue.put_nowait((event, value))
            timing = self.request_timings.get(request_id)
            if event == "token":
                self.token_counts[request_id] += 1
                if timing is not None:
                    timing.next_token()
            elif event in {"done", "error"} and timing is not None and timing.end_at is None:
                record = timing.end(self.token_counts[request_id])
                self.completed_timings.append((request_id, record))
                if self.timing_sink is not None:
                    self.timing_sink(request_id, record)
        except Full:
            if request_id not in self.completed:
                try:
                    self.scheduler.cancel(request_id)
                except Exception as error:
                    self.cleanup_errors.append((request_id, str(error)))
                self.completed.add(request_id)
            while True:
                try:
                    queue.get_nowait()
                except Empty:
                    break
            queue.put_nowait(("error", {"error": "stream consumer exceeded event buffer"}))
            timing = self.request_timings.get(request_id)
            if timing is not None and timing.end_at is None:
                record = timing.end(self.token_counts[request_id])
                self.completed_timings.append((request_id, record))
                if self.timing_sink is not None:
                    self.timing_sink(request_id, record)

    def _run_background(self):
        try:
            while not self._stop.is_set():
                with self.lock:
                    pending = any(item not in self.completed for item in self.streams)
                    if not self.streams:
                        if self._pump_thread is current_thread():
                            self._pump_thread = None
                        return
                if pending:
                    self.pump()
                else:
                    self._wake.wait(0.1)
                    self._wake.clear()
        finally:
            with self.lock:
                if self._pump_thread is current_thread():
                    self._pump_thread = None

    def _start_background(self):
        with self.lock:
            if self._pump_thread is None and not self._stop.is_set():
                self._pump_thread = Thread(target=self._run_background,
                                           name="cascade-batch-pump", daemon=True)
                self._pump_thread.start()
            self._wake.set()

    def close(self):
        self._stop.set()
        self._wake.set()
        thread = self._pump_thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout=2)
        self.scheduler.close()

    def encode_prompt(self, prompt):
        if self.tokenizer is None:
            raise ValueError("text prompts require a tokenizer")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be non-empty text")
        tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not tokens:
            raise ValueError("tokenizer produced an empty prompt")
        return tokens

    def cancel(self, request_id):
        with self.lock:
            if request_id in self.streams and request_id not in self.completed:
                try:
                    self.scheduler.cancel(request_id)
                finally:
                    self._enqueue(request_id, "done", {"status": "cancelled"})
                    self.completed.add(request_id)
                    self._wake.set()

    def pump(self):
        with self.lock:
            try:
                result = self.scheduler.step()
            except Exception as error:
                for request_id, queue in self.streams.items():
                    if request_id in self.completed:
                        continue
                    self.completed.add(request_id)
                    try:
                        self.scheduler.cancel(request_id)
                    except Exception:
                        pass
                    self._enqueue(request_id, "error", {"error": str(error)})
                return
            emitted = getattr(result, "emitted", result)
            failures = getattr(result, "failures", {})
            for request_id, token in emitted.items():
                queue = self.streams.get(request_id)
                if queue is not None and token is not None:
                    value = {"request_id": request_id, "token_id": token}
                    if self.tokenizer is not None:
                        self.generated[request_id].append(int(token))
                        value["text"] = self.tokenizer.decode(
                            self.generated[request_id], skip_special_tokens=True
                        )
                    self._enqueue(request_id, "token", value)
            for request_id, queue in self.streams.items():
                if request_id in self.completed:
                    continue
                owner = getattr(self.scheduler, "owners", {}).get(request_id)
                if owner in failures:
                    self._enqueue(request_id, "error", {"error": str(failures[owner])})
                    self.completed.add(request_id)
                    continue
                request = getattr(self.scheduler, "requests", {}).get(request_id)
                if request is None and owner is not None:
                    request = self.scheduler.replicas[owner].requests.get(request_id)
                if request is not None and request.status in {"finished", "cancelled"}:
                    self._enqueue(request_id, "done", {"status": request.status})
                    self.completed.add(request_id)

    def events(self, request_id):
        """Yield structured events for terminal chat and offline batch callers."""
        queue = self.streams[request_id]
        self._start_background()
        terminal = False
        try:
            while True:
                try:
                    event, value = queue.get_nowait()
                except Empty:
                    try:
                        event, value = queue.get(timeout=0.1)
                    except Empty:
                        continue
                yield event, value
                if event in {"done", "error"}:
                    terminal = True
                    break
        finally:
            try:
                if not terminal:
                    self.cancel(request_id)
            finally:
                with self.lock:
                    self.streams.pop(request_id, None)
                    self._wake.set()
                    self.generated.pop(request_id, None)
                    self.request_timings.pop(request_id, None)
                    self.token_counts.pop(request_id, None)
                    self.completed.discard(request_id)
                    retire = getattr(self.scheduler, "retire", None)
                    if retire is not None:
                        try:
                            retire(request_id)
                        except RuntimeError as error:
                            self.cleanup_errors.append((request_id, str(error)))

    def stream(self, request_id):
        events = self.events(request_id)
        try:
            for event, value in events:
                yield sse_event(event, value)
        finally:
            events.close()

    def collect(self, request_id):
        """Collect one submitted request through the same scheduler as SSE."""
        tokens = []
        text = None
        with closing(self.events(request_id)) as events:
            for event, value in events:
                if event == "error":
                    raise RuntimeError(value["error"])
                if event == "token":
                    tokens.append(value["token_id"])
                    text = value.get("text")
                elif event == "done":
                    return {"request_id": request_id, "token_ids": tokens,
                            "text": text, "status": value["status"]}
        raise RuntimeError("batch request ended without a terminal event")


def make_http_server(service, host="127.0.0.1", port=0):
    """Create a local SSE endpoint; caller owns server lifetime."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            request_started = perf_counter()
            if self.path != "/v1/generate":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("request body size must be 1..65536 bytes")
                body = json.loads(self.rfile.read(size))
                request_id = int(body["request_id"])
                if ("prompt" in body) == ("prompt_tokens" in body):
                    raise ValueError("provide exactly one of prompt or prompt_tokens")
                if "prompt" in body:
                    prompt = service.encode_prompt(body["prompt"])
                else:
                    prompt = body["prompt_tokens"]
                    if not isinstance(prompt, list):
                        raise ValueError("prompt_tokens must be a list")
                sampling = SamplingConfig(**body.get("sampling", {})).validate()
                service.submit(
                    request_id, prompt, sampling=sampling,
                    eos_token_ids=body.get("eos_token_ids", ()),
                    seed=int(body.get("seed", 0)),
                    request_start_seconds=request_started,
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
