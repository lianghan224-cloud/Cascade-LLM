"""Bounded PP evidence. Per-process logs never share an append handle."""

from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import threading
from time import monotonic_ns

import torch

from .attention.paged.bucketed_sdpa import capture_bucketed_sdpa
from .dense_compute import capture_gemm_shapes
from .diagnostic_taps import diagnostic_taps


class PipelineTrace:
    def __init__(self, directory, rank, session, *, observe=False, capture_logits=False,
                 capture_activations=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.session = session
        self.observe = observe
        self.capture_logits = capture_logits
        self.capture_activations = capture_activations
        self._log = (self.directory / f"rank-{rank}.jsonl").open("x", encoding="utf8")
        self._lock = threading.Lock()
        self._current = None
        self._layer = None
        self._attention_seq = 0

    def close(self):
        self._log.close()

    def __call__(self, event, **fields):
        row = dict(event=event, session=self.session, rank=self.rank, pid=os.getpid(),
                   thread=threading.get_native_id(), **fields)
        with self._lock:
            row["time_ns"] = monotonic_ns()
            self._log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            self._log.flush()

    def point(self, name, ticket, **details):
        """No-op by default. CPU tests may inject a bounded pause or failure."""

    def _save(self, filename, tensor):
        with (self.directory / filename).open("xb") as handle:
            torch.save(tensor.detach().to(device="cpu", copy=True).contiguous(), handle)
        return filename

    def activation(self, direction, ticket, tensor):
        path = None
        if self.capture_activations:
            path = self._save(f"activation-{self.rank}-{ticket.microbatch}-{direction}.pt", tensor)
        self("activation_" + direction, step=ticket.step, microbatch=ticket.microbatch,
             shape=list(tensor.shape), dtype=str(tensor.dtype),
             nbytes=tensor.numel() * tensor.element_size(), file=path)

    def logits(self, ticket, tensor):
        if not self.capture_logits:
            return None
        if not torch.isfinite(tensor).all().item():
            raise ValueError("non-finite PP logits")
        return self._save(f"logits-{ticket.microbatch}.pt", tensor)

    def _gemm(self, row):
        self._layer = row["layer"]
        self("gemm", microbatch=self._current.microbatch, **row)
        self.point("gemm", self._current)

    def _attention(self, row, q, k, v, mask, output):
        self("attention_group", microbatch=self._current.microbatch, layer=self._layer, **row)

    def _tap(self, name, *, tensor, **metadata):
        if tensor is not None:
            metadata.update(shape=tuple(tensor.shape), dtype=str(tensor.dtype))
        if name == "q_pre_rope":
            self._layer = metadata["layer"]
        self("tap", point=name, microbatch=self._current.microbatch, **metadata)

    def fusion(self, record):
        self("fusion", microbatch=None if self._current is None else self._current.microbatch,
             **record)

    @contextmanager
    def observing(self, ticket):
        if self._current is not None:
            raise RuntimeError("overlapping local PP execution")
        self._current = ticket
        try:
            with ExitStack() as scopes:
                if self.observe:
                    scopes.enter_context(capture_gemm_shapes(self._gemm))
                    scopes.enter_context(capture_bucketed_sdpa(self._attention))
                    scopes.enter_context(diagnostic_taps(self._tap))
                yield
        finally:
            self._current = None

    # PagedKVRuntime routes and fence transitions are distinct events. Keep
    # the route ID so a later completion cannot be assigned to another item.
    def record(self, row):
        self._attention_seq += 1
        self("attention_route", route_id=self._attention_seq,
             microbatch=None if self._current is None else self._current.microbatch,
             layer_global=self._layer, route=row)
        return self._attention_seq

    def transition(self, route_id, status, error=None, *, unresolved_error=False):
        self("attention_completion", route_id=route_id, status=status, error=error,
             unresolved_error=unresolved_error)
