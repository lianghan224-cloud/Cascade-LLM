"""Unified completion fence for asynchronous KV lifecycle operations."""

from contextlib import nullcontext
from dataclasses import dataclass, field
import threading
import time

from .errors import KVLifecycleError


@dataclass
class KVOperationFence:
    """Describe and bound one asynchronous KV operation.

    The fence owns no Page references itself.  OwnershipManager keeps the
    source/target handles pinned until ``wait`` succeeds or cleanup aborts the
    operation.
    """

    operation_id: str
    request_id: object
    kind: str
    source_handles: tuple = ()
    target_handles: tuple = ()
    cuda_event: object = field(default=None, repr=False)
    io_future: object = field(default=None, repr=False)
    status: str = "submitted"
    error: object = field(default=None, repr=False)
    query_error: object = field(default=None, repr=False)
    wait_succeeded: bool = False
    cancelled: bool = False
    submit_epoch: int = 0
    completion_epoch: object = None
    submission_state: object = field(default=None, repr=False)
    _submission_condition: object = field(default=None, repr=False)
    # The published outcome stays stable while error may record later diagnostics.
    _submission_error: object = field(default=None, init=False, repr=False)

    def begin_submission(self):
        """Opt in before publishing a Fence whose Future is not available yet."""
        if self._submission_condition is not None:
            raise KVLifecycleError("Fence submission has already started")
        self._submission_condition = threading.Condition()
        self.submission_state = "SUBMITTING"
        return self

    @property
    def submission_pending(self):
        with self._submission_condition or nullcontext():
            return self.submission_state == "SUBMITTING"

    def publish_submission(self, *, future=None, error=None):
        condition = self._submission_condition
        if condition is None:
            raise KVLifecycleError("Fence submission was not started")
        with condition:
            if self.submission_state != "SUBMITTING":
                raise KVLifecycleError("Fence submission is already published")
            if error is not None:
                self._submission_error = error
                self.mark_failed(error)
                self.submission_state = "SUBMIT_FAILED"
            else:
                if future is None:
                    raise KVLifecycleError("submitted Fence requires a Future")
                self.io_future = future
                self.submission_state = "SUBMITTED"
            condition.notify_all()
        return self

    def _wait_for_submission(self, deadline):
        condition = self._submission_condition
        if condition is None:
            return
        with condition:
            while self.submission_state == "SUBMITTING":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise KVLifecycleError("Fence submission publication timed out")
                condition.wait(timeout=remaining)
            if self.submission_state == "SUBMIT_FAILED":
                raise KVLifecycleError("Fence submission failed") from self._submission_error

    def query(self):
        with self._submission_condition or nullcontext():
            if self.submission_state == "SUBMITTING":
                return False
            if self.status in {"completed", "failed", "cancelled"}:
                return True
            if self.cuda_event is not None:
                return bool(self.cuda_event.query())
            if self.io_future is not None:
                return bool(self.io_future.done())
            return True

    def wait(self, timeout_seconds=5.0):
        deadline = time.monotonic() + float(timeout_seconds)
        self._wait_for_submission(deadline)
        try:
            while not self.query():
                if time.monotonic() >= deadline:
                    raise KVLifecycleError(
                        "KV operation {} ({}) timed out after {:.3f}s".format(
                            self.operation_id, self.kind, float(timeout_seconds)
                        )
                    )
                time.sleep(0.001)
            # Query provides bounded waiting; synchronize is the final CUDA
            # completion/error observation point and is intentionally
            # injectable by the qualification harness.
            if self.cuda_event is not None and hasattr(
                self.cuda_event, "synchronize"
            ):
                self.cuda_event.synchronize()
        except KVLifecycleError:
            raise
        except BaseException as error:
            self.mark_failed(error)
            raise KVLifecycleError(
                "KV operation {} ({}) event wait failed".format(
                    self.operation_id, self.kind
                )
            ) from error
        if self.io_future is not None and not self.cancelled:
            try:
                self.io_future.result(timeout=0)
            except BaseException as error:
                self.mark_failed(error)
                raise
        with self._submission_condition or nullcontext():
            if self.status == "failed":
                raise KVLifecycleError(
                    "KV operation {} ({}) failed".format(
                        self.operation_id, self.kind
                    )
                ) from self.error
            if self.cancelled:
                self.status = "cancelled"
                raise KVLifecycleError(
                    "KV operation {} ({}) was cancelled".format(
                        self.operation_id, self.kind
                    )
                )
            self.wait_succeeded = True
            self.status = "completed"
            return self

    def mark_completed(self, completion_epoch=None):
        with self._submission_condition or nullcontext():
            if self._submission_condition is not None and (
                self.submission_state == "SUBMITTING" or self.status == "failed"
            ):
                raise KVLifecycleError("cannot complete an unpublished or failed Fence")
            self.status = "completed"
            self.completion_epoch = completion_epoch
            return self

    def mark_failed(self, error, completion_epoch=None):
        with self._submission_condition or nullcontext():
            self.status = "failed"
            self.error = error
            self.completion_epoch = completion_epoch
            return self

    def record_error(self, error):
        """Keep a prior publication failure when a late Worker also fails."""
        with self._submission_condition or nullcontext():
            if self.error is None:
                self.error = error

    def mark_cancelled(self):
        with self._submission_condition or nullcontext():
            if self._submission_condition is None or self.status != "failed":
                self.status = "cancelled"
            return self

    def cancel(self):
        self.cancelled = True
        future = self.io_future
        if future is not None:
            future.cancel()
        if self.query():
            self.mark_cancelled()
        return self
