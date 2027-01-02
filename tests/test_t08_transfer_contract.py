"""Minimal host failures. Events are identity tokens, never CUDA claims."""
from types import SimpleNamespace as NS
import unittest

from layer_streaming.transfer_accounting import WeightTransferLedger


class StreamedContract(unittest.TestCase):
    def setUp(self):
        self.unit = NS(unit_id="layer.attn", layer_id=3, transfer_bytes=32,
                       tensors=(NS(weight_name="q", storage_region="dense", host_offset=0,
                                   storage_bytes=16, device_offset=0, backend="dense"),))
        self.ledger = WeightTransferLedger([self.unit], "cpu", 0, (1, 2), detailed=True)
        self.ready, self.free = object(), object()

    def start(self, slot=0):
        self.entry = self.ledger.start(self.unit, NS(slot_index=slot, reuse_event=None), object())
        self.entry.commands, self.entry.bytes = 1, 16

    def submit(self):
        self.start()
        self.ledger.submitted(self.entry, self.ready)

    def test_no_submission(self):
        self.start()
        with self.assertRaises(RuntimeError):
            self.ledger.consumed("layer.attn", None, self.free)
            self.ledger.finish()

    def test_foreign_submission(self):
        self.start()
        other = WeightTransferLedger([self.unit], "cpu", 1)
        with self.assertRaises(RuntimeError):
            other.submitted(self.entry, self.ready)

    def test_non_coordinates(self):
        for slot in (-1, True, 0.0):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                self.start(slot)

    def test_bad_extent(self):
        self.unit.tensors[0].host_offset = False
        with self.assertRaises(ValueError):
            self.start()

    def test_bad_payload(self):
        self.start()
        self.entry.bytes = 15
        with self.assertRaises(RuntimeError):
            self.ledger.submitted(self.entry, self.ready)

    def test_consumers(self):
        self.submit()
        for args in [("other", "q", (1, 2), 2), ("layer.attn", "k", (1,), 1),
                     ("layer.attn", "q", (True,), 1), ("layer.attn", "q", (2, 2), 2),
                     ("layer.attn", "q", (1,), 1.5)]:
            with self.subTest(args=args), self.assertRaises((ValueError, RuntimeError)):
                self.ledger.gemm(*args)

    def test_incomplete(self):
        self.submit()
        self.ledger.gemm("layer.attn", "q", (1,), 1)
        with self.assertRaises((ValueError, RuntimeError)):
            self.ledger.consumed("layer.attn", self.ready, self.free)
            self.ledger.finish()

    def test_out_of_window(self):
        self.start()
        with self.assertRaises(RuntimeError):
            self.ledger.gemm("layer.attn", "q", (1,), 2)

    def test_ordered_split(self):
        self.submit()
        for owner in (1, 2):
            self.ledger.gemm("layer.attn", "q", (owner,), owner)
        self.ledger.consumed("layer.attn", self.ready, self.free)
        with self.assertRaises(RuntimeError):
            self.ledger.gemm("layer.attn", "q", (1,), 1)
        self.assertEqual(self.ledger.finish()["payload_bytes"], 16)


if __name__ == "__main__":
    unittest.main()
