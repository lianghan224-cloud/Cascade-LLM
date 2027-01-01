"""Offline parser and refusal tests. No framework, driver or device calls."""
import copy
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import l40s_device as device


class Admission(unittest.TestCase):
    def test_missing_authorization_precedes_directory_and_driver(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            out = Path(tmp) / "new"
            with self.assertRaisesRegex(ValueError, "missing device authorization"):
                device.main(["--out", str(out)])
            self.assertFalse(out.exists())

    def test_only_finite_rental_for_exact_product(self):
        scope = dict(mode="rental", sm="sm89", name="NVIDIA L40S",
                     authorization=dict(expires_at=time.time()+100))
        device._admit(scope)
        for delta in [dict(mode="direct"), dict(mode="slurm"), dict(sm="sm86"),
                      dict(name="NVIDIA L40"), dict(name="NVIDIA L40S virtual"),
                      *(dict(authorization=dict(expires_at=n))
                        for n in (None, True, float("inf"), float("nan"), 1))]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                device._admit(dict(scope, **delta))

    def test_pcie_csv_rejects_incomplete_ambiguous_or_wrong_identity(self):
        identity = dict(uuid="fixture", pci="00000000:10:00.0", name="fixture")
        row = "fixture, 0000:10:00.0, fixture, 1, 4, 8, 16, 46068"
        parsed = device._parse_link(row, identity)
        self.assertEqual((parsed["generation"], parsed["width"]), (1, 8))
        self.assertEqual((parsed["max_generation"], parsed["max_width"]), (4, 16))
        for text in ("", row + "\n" + row, row.replace("fixture", "other"),
                     row.replace("10:00", "20:00"), row.replace("46068", "22500"),
                     row.replace("8,", "N/A,"), row.replace("1, 4", "5, 4"),
                     row.replace("8, 16", "16, 8"), row.replace("8, 16", "0, 0")):
            with self.subTest(raw=text), self.assertRaises(ValueError):
                device._parse_link(text, identity)

    def test_h2d_aggregate_units_and_no_missing_or_zero_time(self):
        result = device._bandwidth([1., 2., 3., 2., 2.])
        self.assertAlmostEqual(result["aggregate_GB_s"], device.COPY_BYTES / 2e6)
        for ms in ([], [1] * 4, [1] * 6, [0] * 5, [True] * 5, [float("nan")] * 5):
            with self.assertRaises(ValueError):
                device._bandwidth(ms)


def lifecycle_rows():
    """Logical operations only. This fixture cannot authorize an execution."""
    steps, events = [], []
    for owner in (1, 2):
        pages = []
        for block in (0, 1):
            tick = len(steps)
            steps.append(dict(tick=tick, phase="decode" if block else "prefill", owners=[owner],
                              q_lengths=[1 if block else device.PAGE],
                              start_positions=[device.PAGE * block]))
            page = dict(pool="fixture", page_id=block, generation=owner,
                        logical_block=block, owner_id=owner)
            pages.append(page)
            events.append(dict(name="kv_allocate", tick=tick, **page))
            for layer in range(2):
                write = dict(tick=tick, layer=layer, pages=[page], stream=1, event_id=layer+1,
                             operation_id=f"w{tick}-{layer}")
                read = dict(tick=tick, layer=layer, pages=list(pages), stream=2, event_id=layer+3,
                            operation_id=f"r{tick}-{layer}")
                events.append(dict(name="kv_write", **write))
                if layer == 0:
                    events.append(dict(name="kv_stream_wait", target_stream=2, **write))
                else:
                    events.append(dict(name="kv_wait", **write))
                events.append(dict(name="kv_last_read", **read))
                if layer == 0:
                    events.append(dict(name="kv_wait", **write))
                events.append(dict(name="kv_wait", **read))
        events.extend(dict(name="kv_release", tick=tick, **p) for p in reversed(pages))
    return events, steps


class Dependencies(unittest.TestCase):
    streams = dict(writer=1, attention=2, query=3)

    def test_events_must_cover_both_generations_and_both_layers(self):
        events, steps = lifecycle_rows()
        self.assertEqual(device._dependencies(events, steps, self.streams),
                         dict(cross_stream_waits=4, completed_operations=16, reused_pages=2))
        for name in ("kv_stream_wait", "kv_wait", "kv_release", "kv_last_read"):
            damaged = list(events)
            damaged.pop(next(i for i, e in enumerate(events) if e["name"] == name))
            with self.subTest(missing=name), self.assertRaises(ValueError):
                device._dependencies(damaged, steps, self.streams)

    def test_early_release_wrong_stream_or_stale_generation(self):
        events, steps = lifecycle_rows()
        for name, delta in (("kv_stream_wait", dict(target_stream=1)),
                            ("kv_wait", dict(event_id=99)), ("kv_release", dict(generation=2))):
            damaged = copy.deepcopy(events)
            next(e for e in damaged if e["name"] == name).update(delta)
            with self.subTest(change=name), self.assertRaises(ValueError):
                device._dependencies(damaged, steps, self.streams)
        i = next(i for i, e in enumerate(events) if e["name"] == "kv_release")
        events[i], events[i-1] = events[i-1], events[i]
        with self.assertRaisesRegex(ValueError, "before completion"):
            device._dependencies(events, steps, self.streams)
