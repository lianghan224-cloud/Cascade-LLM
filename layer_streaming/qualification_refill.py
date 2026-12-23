"""Bounded load-fixture gates, not a scheduler. Call under the service lock."""
import threading


class InFlightRefill:
    def __init__(self, scheduler, original_count):
        if original_count < 2:
            raise ValueError("need a survivor besides the victim")
        self.scheduler = scheduler
        self.n = original_count
        self.initial = []
        self.originals_ready = threading.Event()
        self.refill_ready = threading.Event()
        self.victim = self.refill = self.proof = None
        self.at_cancel = self.at_submit = self.at_admit = ()

    def survivors(self):
        active = {r.request_id for r in self.scheduler.active if r.status == "active"}
        return tuple(sorted(active.intersection(self.initial) - {self.victim}))

    def submitted(self, rid):
        if len(self.initial) < self.n:
            if rid in self.initial:
                raise ValueError("repeated original request")
            self.initial.append(rid)
            if len(self.initial) == self.n:
                self.originals_ready.set()
        else:
            if self.victim is None or self.refill is not None or rid in self.initial:
                raise ValueError("unexpected refill submission")
            self.refill = rid
            self.at_submit = self.survivors()
            if not self.at_submit:
                raise ValueError("replacement submitted only after survivors retired")
            self.refill_ready.set()

    def cancelled(self, rid):
        if len(self.initial) != self.n or rid not in self.initial or self.victim is not None:
            raise ValueError("unexpected victim or unadmitted original group")
        self.victim = rid
        self.at_cancel = self.survivors()
        if not self.at_cancel:
            raise ValueError("no survivor active during cancellation")

    def arrival_gate(self):
        if not self.originals_ready.is_set():
            return self.originals_ready
        if self.victim is not None and not self.refill_ready.is_set():
            return self.refill_ready

    def admitted(self, ids):
        if self.refill is not None and self.refill in ids:
            self.at_admit = self.survivors()
            if not set(self.at_admit).intersection(self.at_submit):
                raise ValueError("replacement admitted only after survivors retired")

    def work_completed(self, ids, positions, phase):
        if self.proof is not None or self.refill is None or self.refill not in ids:
            return
        peers = sorted(set(ids).intersection(self.at_cancel, self.at_submit, self.at_admit))
        if peers:
            self.proof = {"originals":list(self.initial),"victim":self.victim,
                          "replacement":self.refill,"survivors_at_cancel":list(self.at_cancel),
                          "survivors_at_submission":list(self.at_submit),
                          "survivors_at_admission":list(self.at_admit),"same_work_item":list(ids),
                          "survivors_in_same_work_item":peers,"phase":phase,
                          "row_positions":[list(v) for v in positions]}

    def verify(self, output):
        if (not self.proof or len(output)!=self.n+1 or self.victim != output[0]["request_id"]
                or self.refill != output[-1]["request_id"]
                or set(self.initial)!={r["request_id"] for r in output[:-1]}):
            raise ValueError("missing actual replacement/survivor admission and same-work-item evidence")
        return self.proof
