"""Independent request and KV ownership across batch scheduler replicas."""

from dataclasses import dataclass

from .kv.types import host_index


@dataclass(frozen=True)
class ReplicaStepResult:
    emitted: dict
    failures: dict


class DataParallelScheduler:
    def __init__(self, replicas):
        self.replicas = tuple(replicas)
        if not self.replicas or len({id(item) for item in self.replicas}) != len(self.replicas):
            raise ValueError("data parallel replicas must be nonempty and distinct")
        self.owners = {}
        self.next_replica = 0
        self.shutdown_state = "open"
        self._closed_ranks = set()

    def submit(self, request_id, prompt_tokens, **kwargs):
        if self.shutdown_state != "open":
            raise RuntimeError("replica scheduler is closed")
        request_id = host_index(request_id, "request_id")
        if request_id in self.owners:
            raise ValueError("duplicate request ID across replicas")
        rank = self.next_replica
        request = self.replicas[rank].submit(request_id, prompt_tokens, **kwargs)
        self.owners[request_id] = rank
        self.next_replica = (rank + 1) % len(self.replicas)
        return request

    def cancel(self, request_id):
        request_id = host_index(request_id, "request_id")
        return self.replicas[self.owners[request_id]].cancel(request_id)

    def retire(self, request_id):
        request_id = host_index(request_id, "request_id")
        rank = self.owners[request_id]
        status = self.replicas[rank].retire(request_id)
        del self.owners[request_id]
        return status

    def step(self):
        if self.shutdown_state != "open":
            raise RuntimeError("replica scheduler is closed")
        emitted = {}
        failures = {}
        for rank, replica in enumerate(self.replicas):
            try:
                emitted.update(replica.step())
            except Exception as error:
                failures[rank] = error
        return ReplicaStepResult(emitted, failures)

    def close(self):
        """Close each replica, keeping terminal owners until consumers retire them."""
        if self.shutdown_state == "closed":
            return
        if self.shutdown_state == "closing":
            raise RuntimeError("replica shutdown is already in progress")
        self.shutdown_state = "closing"
        failures = {}
        for rank, replica in enumerate(self.replicas):
            if rank in self._closed_ranks:
                continue
            try:
                replica.close()
            except BaseException as error:
                failures[rank] = error
            else:
                self._closed_ranks.add(rank)
        if failures:
            self.shutdown_state = "close_failed"
            error = RuntimeError(f"replica shutdown failed at ranks {tuple(failures)}")
            error.replica_failures = failures
            error.kv_cleanup_errors = tuple(failures.values())
            raise error from error.kv_cleanup_errors[0]
        self.shutdown_state = "closed"
