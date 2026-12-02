"""Store doorbell keeps idle PP ranks out of timed process-group receives."""

import unittest

from layer_streaming.pipeline_batch_runtime import wait_for_command


class FakeStore:
    def __init__(self, clock, announced_at=None, heartbeat=True):
        self.clock = clock
        self.announced_at = announced_at
        self.heartbeat = heartbeat
        self.deleted = []

    def check(self, keys):
        if keys == ["cascade:heartbeat"]:
            return self.heartbeat
        return self.announced_at is not None and self.clock[0] >= self.announced_at

    def get(self, key):
        return str(int(self.clock[0])).encode()

    def delete_key(self, key):
        self.deleted.append(key)


class PipelineIdleTest(unittest.TestCase):
    def test_idle_longer_than_work_timeout_accepts_command(self):
        now = [0.0]
        store = FakeStore(now, announced_at=12.0)
        wait_for_command(store, 7, lease_seconds=3, clock=lambda: now[0],
                         pause=lambda duration: now.__setitem__(0, now[0] + duration))
        self.assertGreaterEqual(now[0], 12.0)
        self.assertEqual(store.deleted, ["cascade:command:7"])

    def test_lost_coordinator_expires_idle_lease(self):
        now = [0.0]
        store = FakeStore(now, heartbeat=False)
        with self.assertRaisesRegex(TimeoutError, "heartbeat expired"):
            wait_for_command(store, 0, lease_seconds=2, clock=lambda: now[0],
                             pause=lambda duration: now.__setitem__(0, now[0] + duration))
        self.assertGreaterEqual(now[0], 2)


if __name__ == "__main__":
    unittest.main()
