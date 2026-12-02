"""The public Dense callers share one resource order and rollback path."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from layer_streaming.engine import open_dense_streaming_resources


class Resource:
    def __init__(self, name, events, *, fail=False):
        self.name = name
        self.events = events
        self.fail = fail

    def __enter__(self):
        self.events.append("open:" + self.name)
        if self.fail:
            raise RuntimeError("failed " + self.name)
        return self

    def __exit__(self, *_):
        self.events.append("close:" + self.name)

    def load_checkpoint(self, checkpoint, *, allow_extra=False):
        self.events.append(("load", checkpoint, allow_extra))

    def configure_backend_phase_plan(self, plan):
        self.events.append(("backend", plan))


class EngineResourcesTest(unittest.TestCase):
    def test_shared_builder_orders_resources_and_rolls_back(self):
        plan = SimpleNamespace(vocab=SimpleNamespace(
            stream_embedding=True, stream_lm_head=False,
            embedding_name="embed", lm_head_name="head",
        ), weights={"embed": object()})
        for failed in (None, "runtime"):
            with self.subTest(failed=failed):
                events = []
                def make(name):
                    return Resource(name, events, fail=name == failed)
                with (patch("layer_streaming.engine.MultiDtypeWeightStore",
                            side_effect=lambda *a, **kw: make("store")),
                      patch("layer_streaming.engine.MixedResidentDeviceArena",
                            side_effect=lambda *a, **kw: make("resident")),
                      patch("layer_streaming.engine.MixedDtypeRuntime",
                            side_effect=lambda *a, **kw: make("runtime")),
                      patch("layer_streaming.engine.MixedVocabStreamingRuntime",
                            side_effect=lambda *a, **kw: make("vocab"))):
                    with ExitStack() as stack:
                        if failed:
                            with self.assertRaisesRegex(RuntimeError, "failed runtime"):
                                open_dense_streaming_resources(
                                    stack, plan, "/checkpoint", "cuda:7",
                                    backend_phase_plan="phase",
                                )
                        else:
                            opened = open_dense_streaming_resources(
                                stack, plan, "/checkpoint", "cuda:7",
                                backend_phase_plan="phase",
                            )
                            self.assertEqual(opened.runtime.name, "runtime")
                self.assertEqual(events[:3], ["open:store", ("load", "/checkpoint", False),
                                              "open:resident"])
                self.assertEqual(events[-2:], ["close:resident", "close:store"])
                if not failed:
                    self.assertIn("close:vocab", events)


if __name__ == "__main__":
    unittest.main()
