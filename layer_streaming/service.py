"""Minimal SSE gateway over the existing batch scheduler contract."""

import json
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Full, Queue
import select
from threading import Event, RLock, Thread, current_thread
from time import perf_counter

import torch

from .batch_scheduler import BatchAdmissionQueueFull
from .chat import SamplingConfig


def sse_event(event, value):
    return ("event: {}\ndata: {}\n\n".format(
        event, json.dumps(value, separators=(",", ":")),
    )).encode("utf-8")


def _unique_object(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON field")
        output[key] = value
    return output


@dataclass(frozen=True)
class BatchDemandPolicy:
    """Private opt-in wire credit and idle budget for an already valid schedule."""

    idle_lease_seconds: int

    def __post_init__(self):
        if type(self.idle_lease_seconds) is not int or not 1 <= self.idle_lease_seconds <= 120:
            raise ValueError("batch consumer idle lease must be 1..120 seconds")

    @property
    def event_capacity(self):
        # At most one credited token is queued, plus one terminal event.
        return 2

    @property
    def write_timeout_seconds(self):
        return min(5, self.idle_lease_seconds)


class StreamingBatchService:
    """Request IDs increase for this service lifetime, so late cancels cannot hit a new request."""

    def __init__(self, scheduler, tokenizer=None, *, max_pending_events=256,
                 timing=None, timing_sink=None, default_eos_token_ids=(), chat_template_date=None,
                 pull_delivery=False, batch_demand_policy=None):
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.default_eos_token_ids = frozenset(default_eos_token_ids)
        self.chat_template_date = chat_template_date
        self.streams = {}
        self.generated = {}
        self.completed = set()
        self.cleanup_errors = deque(maxlen=64)
        self.last_request_id = None
        self.peak_batch_width = 0
        self.timing = timing
        self.timing_sink = timing_sink
        self.request_timings = {}
        self.completed_timings = deque(maxlen=64)
        self.token_counts = {}
        self.lock = RLock()
        self.max_pending_events = int(max_pending_events)
        if self.max_pending_events < 2:
            raise ValueError("max_pending_events must be at least two")
        self.pull_delivery = bool(pull_delivery)
        if batch_demand_policy is not None and (
                type(batch_demand_policy) is not BatchDemandPolicy or not self.pull_delivery):
            raise ValueError("batch demand policy requires explicit pull delivery")
        self.batch_demand_policy = batch_demand_policy
        self._consumer_demand = set()
        if self.batch_demand_policy is not None:
            if self.max_pending_events not in (256, self.batch_demand_policy.event_capacity):
                raise ValueError("batch demand owns the event queue bound")
            self.max_pending_events = self.batch_demand_policy.event_capacity
            self._consumer_idle_since = {}
            self._consumer_attached = set()
            self._consumer_clock = perf_counter
            self.scheduler.has_consumer_work(frozenset())
        elif self.pull_delivery:
            # Fail before listening if the scheduler cannot honor exact FIFO B1 demand.
            self.scheduler.next_single_request_id()
        self._pump_thread = None
        self._stop = Event()
        self._wake = Event()

    def submit(self, request_id, prompt_tokens, *, _borrow_for_http=False, **kwargs):
        with self.lock:
            if self._stop.is_set():
                raise RuntimeError("streaming service is closed")
            if _borrow_for_http and self.batch_demand_policy is None:
                raise ValueError("early HTTP queue binding requires the batch demand policy")
            request_start_seconds = kwargs.pop("request_start_seconds", None)
            if request_id is None:
                request_id = 1 if self.last_request_id is None else self.last_request_id + 1
            request_id = int(request_id)
            if self.last_request_id is not None and request_id <= self.last_request_id:
                raise ValueError("stream request IDs must increase within one service instance")
            if request_id in self.streams:
                raise ValueError("duplicate stream request ID")
            kwargs.setdefault("eos_token_ids", self.default_eos_token_ids)
            request = self.scheduler.submit(request_id, prompt_tokens, **kwargs)
            self.last_request_id = request_id
            queue = self.streams[request_id] = Queue(maxsize=self.max_pending_events)
            if _borrow_for_http:
                # Bind queue ownership before the handler can block writing
                # headers, but grant credit only once it consumes events.
                self._consumer_attached.add(request_id)
            self.generated[request_id] = []
            self.token_counts[request_id] = 0
            if self.timing is not None:
                self.request_timings[request_id] = self.timing.request(
                    start_at=request_start_seconds,
                    scope=("http_to_service_queue" if request_start_seconds is not None
                           else "service_submit"))
            if self.batch_demand_policy is not None:
                self._consumer_idle_since[request_id] = self._consumer_clock()
                try:
                    self._start_background()
                except Exception:
                    # No credit exists for this submit; cancel and retire only
                    # its queued state if the optional consumer worker cannot start.
                    try:
                        self.release_stream(request_id)
                    except Exception as cleanup_error:
                        self.cleanup_errors.append((request_id, str(cleanup_error)))
                    raise
            self._wake.set()
            return (request, queue) if _borrow_for_http else request

    def _enqueue(self, request_id, event, value):
        queue = self.streams.get(request_id)
        if queue is None:
            return
        self._consumer_demand.discard(request_id)
        try:
            queue.put_nowait((event, value))
            if self.batch_demand_policy is not None:
                if event == "token":
                    self._consumer_idle_since[request_id] = self._consumer_clock()
                else:
                    self._consumer_idle_since.pop(request_id, None)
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
            if self.batch_demand_policy is not None:
                self._consumer_idle_since.pop(request_id, None)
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

    def _expire_batch_consumers(self):
        # Called only under the service lock, outside model work. A credited
        # waiting request or an already launched model tick is not an idle lease.
        now = self._consumer_clock()
        for request_id, idle_since in tuple(self._consumer_idle_since.items()):
            if (request_id not in self._consumer_demand and request_id not in self.completed
                    and now - idle_since >= self.batch_demand_policy.idle_lease_seconds):
                try:
                    self.cancel(request_id)
                except Exception as error:
                    self.cleanup_errors.append((request_id, str(error)))
        self._retire_completed_batch_streams()

    def _retire_completed_batch_streams(self):
        if self.batch_demand_policy is None:
            return
        # An attached event generator already owns a local reference to its
        # queue. After buffering terminal status, registry ownership can end
        # even if that generator never resumes. Never retire an unproven owner.
        for request_id in tuple(self.completed):
            request = self.scheduler.requests.get(request_id)
            if request is not None and request.status in ("finished", "cancelled"):
                self.release_stream(request_id, cancel=False)

    def _fail_pending_streams(self, error):
        for request_id in self.streams:
            if request_id in self.completed:
                continue
            self.completed.add(request_id)
            try:
                self.scheduler.cancel(request_id)
            except Exception:
                pass
            self._enqueue(request_id, "error", {"error": str(error)})
        self._retire_completed_batch_streams()

    @torch.inference_mode()
    def _run_background(self):
        try:
            while not self._stop.is_set():
                with self.lock:
                    if not self.streams:
                        if self._pump_thread is current_thread():
                            self._pump_thread = None
                        return
                    if self.batch_demand_policy is not None:
                        try:
                            self._expire_batch_consumers()
                            pending = self.scheduler.has_consumer_work(frozenset(self._consumer_demand))
                        except Exception as error:
                            self._fail_pending_streams(error)
                            pending = False
                    elif self.pull_delivery:
                        pending = self.scheduler.next_single_request_id() in self._consumer_demand
                    else:
                        pending = any(item not in self.completed for item in self.streams)
                    if not pending:
                        self._wake.clear()
                if pending:
                    self.pump()
                else:
                    self._wake.wait(0.1)
        finally:
            with self.lock:
                if self._pump_thread is current_thread():
                    self._pump_thread = None

    def _start_background(self):
        with self.lock:
            if self._pump_thread is None and not self._stop.is_set():
                self._pump_thread = Thread(target=self._run_background,
                                           name="cascade-batch-pump", daemon=True)
                try:
                    self._pump_thread.start()
                except Exception:
                    if self.batch_demand_policy is not None:
                        self._pump_thread = None
                    raise
            self._wake.set()

    def close(self):
        self._stop.set()
        self._wake.set()
        # Serialize with a running model step. Notify every blocked consumer
        # before closing the runtime, including requests still in admission.
        with self.lock:
            for request_id in tuple(self.streams):
                if request_id not in self.completed:
                    try:
                        self.cancel(request_id)
                    except Exception as error:
                        self.cleanup_errors.append((request_id, str(error)))
            self._retire_completed_batch_streams()
        thread = self._pump_thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout=2)
        self.scheduler.close()

    def is_ready(self):
        return not self._stop.is_set()

    def encode_prompt(self, prompt):
        if self.tokenizer is None:
            raise ValueError("text prompts require a tokenizer")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be non-empty text")
        tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not tokens:
            raise ValueError("tokenizer produced an empty prompt")
        return tokens

    def encode_messages(self, messages):
        if not getattr(self.tokenizer, "chat_template", None):
            raise ValueError("checkpoint lacks a chat template")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        for message in messages:
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] not in ("system", "user", "assistant")
                    or not isinstance(message["content"], str)):
                raise ValueError("each message needs a supported role and text content")
        if messages[-1]["role"] != "user":
            raise ValueError("last chat message must come from the user")
        # The checkpoint template already inserts BOS and the assistant header.
        template_args = ({"date_string": self.chat_template_date}
                         if self.chat_template_date is not None else {})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, truncation=False, **template_args,
        )

    def submit_body(self, body, started, *, _borrow_for_http=False):
        if not isinstance(body, dict):
            raise ValueError("request must be a JSON object")
        unknown = body.keys() - {"request_id", "messages", "prompt", "prompt_tokens",
                                 "sampling", "eos_token_ids", "seed"}
        if unknown:
            raise ValueError("unsupported request field")
        if "request_id" in body and (type(body["request_id"]) is not int
                                     or not 0 <= body["request_id"] < 2 ** 63 - 1):
            raise ValueError("request_id must be a non-negative integer below 2^63-1")
        if type(body.get("seed", 0)) is not int or not 0 <= body.get("seed", 0) < 2 ** 63:
            raise ValueError("seed must be an unsigned 63-bit integer")
        keys = body.keys() & {"prompt", "prompt_tokens", "messages"}
        if len(keys) != 1:
            raise ValueError("provide exactly one of prompt, prompt_tokens or messages")
        if "messages" in keys:
            prompt = self.encode_messages(body["messages"])
        elif "prompt" in keys:
            prompt = self.encode_prompt(body["prompt"])
        else:
            prompt = body["prompt_tokens"]
            if not isinstance(prompt, list) or any(type(t) is not int or t < 0 for t in prompt):
                raise ValueError("prompt_tokens must be a list of non-negative integers")
        options = {}
        if "eos_token_ids" in body:
            eos = body["eos_token_ids"]
            if not isinstance(eos, list) or any(type(t) is not int or t < 0 for t in eos):
                raise ValueError("eos_token_ids must be a list of non-negative integers")
            options["eos_token_ids"] = eos
        if not isinstance(body.get("sampling", {}), dict):
            raise ValueError("sampling must be an object")
        sampling = SamplingConfig(**body.get("sampling", {})).validate()
        if _borrow_for_http:
            options["_borrow_for_http"] = True
        return self.submit(
            body.get("request_id"), prompt, sampling=sampling,
            seed=body.get("seed", 0), request_start_seconds=started, **options,
        )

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
            if self._stop.is_set():
                return
            try:
                if self.batch_demand_policy is not None:
                    self._expire_batch_consumers()
                    demand = frozenset(self._consumer_demand)
                    if not self.scheduler.has_consumer_work(demand):
                        return
                    result = self.scheduler.step(consumer_demand=demand)
                else:
                    if (self.pull_delivery
                            and self.scheduler.next_single_request_id() not in self._consumer_demand):
                        return
                    result = self.scheduler.step()
            except Exception as error:
                self._fail_pending_streams(error)
                return
            emitted = getattr(result, "emitted", result)
            self.peak_batch_width = max(self.peak_batch_width, len(emitted))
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
                    done = {"status": request.status}
                    if request.status == "finished" and getattr(request, "generated", None):
                        done["finish_reason"] = (
                            "eos" if request.generated[-1] in getattr(request, "eos_token_ids", ())
                            else "length")
                        done["output_tokens"] = len(request.generated)
                    self._enqueue(request_id, "done", done)
                    self.completed.add(request_id)
            self._retire_completed_batch_streams()

    def events(self, request_id, *, disconnected=None, _borrowed_queue=None):
        """Yield structured events for terminal chat and offline batch callers."""
        if self.batch_demand_policy is None:
            queue = self.streams[request_id]
        elif _borrowed_queue is not None:
            queue = _borrowed_queue
        else:
            with self.lock:
                queue = self.streams.get(request_id)
                if queue is None:
                    return
                if request_id in self._consumer_attached:
                    raise RuntimeError("batch stream already has an event consumer")
                self._consumer_attached.add(request_id)
        self._start_background()
        terminal = False
        try:
            while True:
                if disconnected is not None and disconnected():
                    break
                if self.pull_delivery:
                    with self.lock:
                        if self.batch_demand_policy is not None:
                            self._expire_batch_consumers()
                        if request_id not in self.streams:
                            if self.batch_demand_policy is None or queue.empty():
                                break
                            # The direct owner retired; drain only the borrowed
                            # terminal queue and never grant this ID more work.
                        elif request_id not in self.completed and queue.empty():
                            self._consumer_demand.add(request_id)
                            if self.batch_demand_policy is not None:
                                self._consumer_idle_since.pop(request_id, None)
                            self._wake.set()
                try:
                    event, value = queue.get_nowait()
                except Empty:
                    try:
                        event, value = queue.get(timeout=0.05 if disconnected is not None else 0.1)
                    except Empty:
                        continue
                yield event, value
                if event in {"done", "error"}:
                    terminal = True
                    break
        finally:
            self.release_stream(request_id, cancel=not terminal)

    def release_stream(self, request_id, *, cancel=True):
        """Idempotent disconnect cleanup, including clients lost before headers."""
        with self.lock:
            if request_id not in self.streams:
                return
            try:
                if cancel:
                    self.cancel(request_id)
            finally:
                self.streams.pop(request_id, None)
                self._consumer_demand.discard(request_id)
                if self.batch_demand_policy is not None:
                    self._consumer_idle_since.pop(request_id, None)
                    self._consumer_attached.discard(request_id)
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

    def stream(self, request_id, *, disconnected=None, _borrowed_queue=None):
        events = self.events(request_id, disconnected=disconnected, **(
            {"_borrowed_queue": _borrowed_queue} if _borrowed_queue is not None else {}))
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


def make_http_server(service, host="127.0.0.1", port=0, *, readiness=None):
    """Create a local SSE endpoint; caller owns server lifetime."""
    if service.pull_delivery and not hasattr(select, "poll"):
        raise RuntimeError("pull-delivery SSE requires POSIX socket polling")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            request_started = perf_counter()
            if self.path != "/v1/generate":
                self.send_error(404)
                return
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("expected one Content-Length and no Transfer-Encoding")
                size = int(lengths[0])
                if not 0 < size <= 2 ** 21:
                    raise ValueError("request body size must be 1..2097152 bytes")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("incomplete request body")
                body = json.loads(raw, object_pairs_hook=_unique_object)
                borrowed_queue = None
                if service.batch_demand_policy is not None:
                    request, borrowed_queue = service.submit_body(body, request_started, _borrow_for_http=True)
                    request_id = request.request_id
                else:
                    request_id = service.submit_body(body, request_started).request_id
            except (KeyError, TypeError, ValueError, RuntimeError, OverflowError, RecursionError) as error:
                payload = json.dumps({"error": str(error)}).encode("utf-8")
                overloaded = service.pull_delivery and isinstance(error, BatchAdmissionQueueFull)
                self.send_response(429 if overloaded else 400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(payload)
                return
            disconnected = None
            if service.pull_delivery:
                # Inspect local socket error/hangup without consuming bytes. In
                # particular, do not treat client write-half-close as cancel.
                poller = select.poll()
                poller.register(self.connection, select.POLLERR | select.POLLHUP | select.POLLNVAL)
                def disconnected():
                    return bool(poller.poll(0))
            stream = service.stream(request_id, disconnected=disconnected, **(
                {"_borrowed_queue": borrowed_queue} if borrowed_queue is not None else {}))
            try:
                if service.batch_demand_policy is not None:
                    self.connection.settimeout(service.batch_demand_policy.write_timeout_seconds)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for event in stream:
                    self.wfile.write(event)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except TimeoutError:
                if service.batch_demand_policy is None:
                    raise
            finally:
                stream.close()
                # A disconnect during headers leaves an unstarted generator,
                # whose close() cannot enter events()'s finally clause.
                service.release_stream(request_id)
                self.close_connection = True

    if readiness is not None:
        def get_ready(handler):
            if handler.path != "/healthz":
                handler.send_error(404)
                return
            ready, metadata = readiness()
            status = 200 if ready else 503
            payload = json.dumps({"status": "ready" if ready else "not_ready", **metadata}).encode("utf-8")
            handler.send_response(status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Cache-Control", "no-store")
            handler.end_headers()
            handler.wfile.write(payload)
        Handler.do_GET = get_ready

    return ThreadingHTTPServer((host, port), Handler)
