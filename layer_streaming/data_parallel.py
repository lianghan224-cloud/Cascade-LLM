"""Independent request and KV ownership across batch scheduler replicas."""

from dataclasses import dataclass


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

    def submit(self, request_id, prompt_tokens, **kwargs):
        if request_id in self.owners:
            raise ValueError("duplicate request ID across replicas")
        rank = self.next_replica
        request = self.replicas[rank].submit(request_id, prompt_tokens, **kwargs)
        self.owners[request_id] = rank
        self.next_replica = (rank + 1) % len(self.replicas)
        return request

    def cancel(self, request_id):
        return self.replicas[self.owners[request_id]].cancel(request_id)

    def retire(self, request_id):
        rank = self.owners[request_id]
        status = self.replicas[rank].retire(request_id)
        del self.owners[request_id]
        return status

    def step(self):
        emitted = {}
        failures = {}
        for rank, replica in enumerate(self.replicas):
            try:
                emitted.update(replica.step())
            except Exception as error:
                failures[rank] = error
        return ReplicaStepResult(emitted, failures)
