"""Interruption of a CPU controller must not abandon a private worker group."""
from contextlib import ExitStack
import signal
import unittest
from unittest.mock import Mock, call, patch

from tools import t08_actors as actors


class ControllerTests(unittest.TestCase):
    def setUp(self):
        context = ExitStack()
        self.addCleanup(context.close)
        self.signals = {s: object() for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        old = self.signals.copy()
        self.addCleanup(self.assertEqual, self.signals, old)

        def register(sig, handler):
            former = self.signals[sig]
            self.signals[sig] = handler
            return former
        context.enter_context(patch.object(signal, "signal", side_effect=register))
        self.group = Mock(returncode=None, pid=123)
        self.spawn = context.enter_context(patch.object(actors.subprocess, "Popen", return_value=self.group))
        self.stop = context.enter_context(patch.object(actors.os, "killpg"))
        self.waitid = context.enter_context(patch.object(actors.os, "waitid", return_value=object()))

    def test_interrupt_after_launch(self):
        with self.assertRaisesRegex(InterruptedError, "controller interrupted"):
            with actors._cpu_session(["worker"], None):
                self.signals[signal.SIGTERM](signal.SIGTERM, None)
        self.assertTrue(self.spawn.call_args.kwargs["start_new_session"])
        self.assertEqual(self.stop.call_args_list, [call(123, signal.SIGTERM), call(123, signal.SIGKILL)])
        self.assertTrue(self.waitid.call_args.args[2] & actors.os.WNOWAIT)
        self.group.wait.assert_called_once()

    def test_interrupt_inside_creation_and_timeout(self):
        def spawn(*args, **kwargs):
            self.signals[signal.SIGHUP](signal.SIGHUP, None)
            return self.group
        self.spawn.side_effect = spawn
        self.waitid.return_value = None
        clock = patch.object(actors.time, "monotonic", side_effect=[0., 4.])
        clock.start()
        self.addCleanup(clock.stop)
        with self.assertRaisesRegex(InterruptedError, "during launch"):
            with actors._cpu_session(["worker"], None):
                self.fail("launched work after cancellation")
        self.assertEqual(self.stop.call_args_list, [call(123, signal.SIGTERM), call(123, signal.SIGKILL)])
        self.group.wait.assert_called_once()
        self.waitid.assert_not_called()

    def test_setup_failure_and_normal_return_do_not_signal(self):
        self.spawn.side_effect = OSError("setup")
        with self.assertRaisesRegex(OSError, "setup"):
            with actors._cpu_session(["worker"], None):
                self.fail("creation failed")
        self.spawn.side_effect = None
        with actors._cpu_session(["worker"], None) as child:
            child.returncode = 0
        self.stop.assert_not_called()

    def test_failed_gone_and_repeated_signals(self):
        def stop(pid, sig):
            self.signals[signal.SIGINT](signal.SIGINT, None)
            raise ProcessLookupError
        self.stop.side_effect = stop
        with self.assertRaisesRegex(ValueError, "startup"):
            with actors._cpu_session(["worker"], None):
                raise ValueError("startup")
        self.group.wait.assert_called_once()


class CpuGroupTests(unittest.TestCase):
    def test_multi_rank_supervisor_only_starts_assigned_cpu_ranks(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools import t08_cpu_group as group
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "plan.json"
            args = ["--spec", str(spec)]
            options = dict(layer_counts=[1, 3, 1], output=str(root / "service"))
            spec.write_text(json.dumps(options))
            workers = [Mock(pid=100+i, returncode=0) for i in range(3)]
            for child in workers:
                child.poll.return_value = 0
            with patch.object(group.subprocess, "Popen", side_effect=workers) as spawn:
                group.main(args)
            self.assertEqual(spawn.call_count, 3)
            for i, command in enumerate(spawn.call_args_list):
                argv, = command.args
                self.assertEqual(Path(argv[3]).resolve(), Path(group.__file__).with_name("t08_worker.py").resolve())
                self.assertEqual(argv[1:3], ["-B", "-I"])
                self.assertEqual(argv[-2:], ["--rank", str(i)])
                workers[i].wait.assert_called_once()
            rows = json.loads((root/"service"/"group.json").read_text())["workers"]
            self.assertEqual(rows, [dict(pid=100+i, exit=0, rank=i) for i in range(3)])
            spec.write_text(json.dumps(dict(options, device="cuda")))
            with patch.object(group.subprocess, "Popen") as spawn, self.assertRaises(SystemExit):
                group.main(args)
            spawn.assert_not_called()
