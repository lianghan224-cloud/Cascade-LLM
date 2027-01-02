"""Independent black-box host tests: a fake Docker records literal argv."""
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import uuid

TARGET = Path(__file__).resolve().parents[1] / "deployment/docker/cascade_quick.py"
IMAGE = "sha256:" + "a" * 64
REV = "b" * 40
FAKE = r"""
import json, os, sys
a = sys.argv[1:]
with open(os.environ["QUICK_ARGV_LOG"], "a") as f:
    f.write(json.dumps(a) + "\n")
mode = os.environ["QUICK_CASE"]
if a[:2] == ["context", "inspect"]:
    print("unix:///var/run/docker.sock")
elif a[:1] == ["info"]:
    if mode == "denied":
        sys.exit("permission denied on docker.sock")
    print("27.5.1")
elif a[:2] == ["image", "inspect"]:
    if mode == "missing":
        sys.exit("No such image")
    print(("sha256:" + "c"*64 if mode == "wrong_id" else "sha256:" + "a"*64) + " " + "b"*40)
elif a[:1] == ["run"] and a[-3:] == ["doctor", "--mode", "quick"]:
    print("source integrity verify OK")
    print(json.dumps({"ok": True, "image_manifest": {
      "git_commit": "c"*40 if mode == "wrong_revision" else "b"*40,
      "image_type": "builder" if mode == "wrong_type" else "runtime",
      "provider_bundle": "generic"}}))
elif a[:1] == ["run"] and a[-1] in ("quick-plan", "quick-demo"):
    if mode == "wrong_digest":
        print("checkpoint digest mismatch", file=sys.stderr)
        sys.exit(27)
    print("FAKE RESULT ONLY")
else:
    sys.exit("unexpected docker invocation")
"""

class Host(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.models = self.root / "model literal space;not-a-command"
        self.models.mkdir()
        self.log = self.root / "argv"
        exe = self.root / "docker"
        exe.write_text("#!" + sys.executable + "\n" + FAKE)
        exe.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        nvidia = self.root / "nvidia-smi"
        nvidia.write_text("#!" + sys.executable + "\nimport sys\n"
                          "if '--query-gpu=uuid' in sys.argv: print(sys.argv[2])\n")
        nvidia.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        self.gpu = "GPU-" + str(uuid.uuid4())

    def run_cli(self, *argv, case="ok", path=None, **override):
        env = {"PATH": str(self.root) if path is None else path,
               "QUICK_ARGV_LOG": str(self.log), "QUICK_CASE": case,
               "DOCKER_HOST": "unix:///var/run/docker.sock", **override}
        proc = subprocess.run([sys.executable, str(TARGET), *argv], cwd=self.root,
                              env=env, text=True, capture_output=True, timeout=10)
        calls = [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []
        return proc, calls

    def test_no_docker_is_actionable(self):
        proc, calls = self.run_cli("doctor", "--image", IMAGE, path="/nonexistent")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Docker", proc.stderr)
        self.assertFalse(calls)

    def test_remote_endpoint_rejects_before_contact(self):
        proc, calls = self.run_cli("doctor", "--image", IMAGE, DOCKER_HOST="tcp://127.0.0.1:2375")
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(calls)

    def test_plan_only_passes_one_readonly_model_bind(self):
        proc, calls = self.run_cli("plan", "--image", IMAGE, "--model", str(self.models))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        runs = [a for a in calls if a[0] == "run"]
        self.assertEqual(len(runs), 2)
        self.assertNotIn("--mount", runs[0])
        self.assertEqual(runs[1][-2:], [IMAGE, "quick-plan"])
        mounts = [a[idx+1] for a in [runs[1]] for idx, val in enumerate(a) if val == "--mount"]
        self.assertEqual(len(mounts), 1)
        self.assertIn(f"src={self.models},dst=/checkpoint,readonly", mounts[0])
        for a in runs:
            self.assertIn("--network=none", a)
            self.assertIn("--read-only", a)
            self.assertIn("--pull=never", a)
            self.assertIn("CUDA_VISIBLE_DEVICES=-1", a)
            self.assertFalse(any(x in a for x in ("--gpus", "--publish", "-p", "--privileged")))
            self.assertFalse(any(x.startswith("CASCADE_RUN_PREFLIGHT=") for x in a))

    def test_identity_denials(self):
        for case in ("wrong_revision", "wrong_type", "wrong_id", "missing", "denied"):
            with self.subTest(case=case):
                self.log.unlink(missing_ok=True)
                proc, calls = self.run_cli("plan", "--image", IMAGE, "--model", str(self.models), case=case)
                self.assertNotEqual(proc.returncode, 0, proc.stdout)
                self.assertFalse(any("quick-plan" in a for a in calls))
                self.assertTrue(all(a[0] not in ("pull", "build") for a in calls))

    def test_expected_commit_rejects_before_run(self):
        proc, calls = self.run_cli("doctor", "--image", IMAGE, "--source-commit", "c"*40)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(all(a[0] != "run" for a in calls))

    def test_short_uuid_and_service_disabled(self):
        for args in (("serve",), ("stop",), ("demo", "--model", str(self.models), "--gpu", "0")):
            with self.subTest(args=args):
                proc, calls = self.run_cli(*args, "--image", IMAGE)
                self.assertEqual(proc.returncode, 2)
                self.assertFalse(calls)

    def test_uuid_lock_conflict(self):
        path = Path(f"/tmp/cascade-{self.gpu}.lock")
        self.addCleanup(path.unlink, missing_ok=True)
        with path.open("x") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            proc, calls = self.run_cli("demo", "--image", IMAGE, "--model", str(self.models), "--gpu", self.gpu)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("lock", proc.stderr)
        self.assertFalse(any("quick-demo" in a for a in calls))

    def test_demo_forwards_pinned_uuid_and_preserves_container_error(self):
        self.addCleanup(Path(f"/tmp/cascade-{self.gpu}.lock").unlink, missing_ok=True)
        proc, calls = self.run_cli("demo", "--image", IMAGE, "--model", str(self.models), "--gpu", self.gpu,
                                   "--checkpoint-sha256", "d"*64, case="wrong_digest")
        self.assertEqual(proc.returncode, 27)
        launch = calls[-1]
        self.assertEqual(launch[-2:], [IMAGE, "quick-demo"])
        self.assertEqual(launch[launch.index("--gpus") + 1], "device="+self.gpu)
        self.assertIn("CASCADE_QUICK_CHECKPOINT_SHA256=" + "d"*64, launch)
        self.assertIn("--network=none", launch)
        self.assertFalse(any(x in launch for x in ("-p", "--publish", "--privileged")))

    def test_client_abort_cleans_only_own_cid_and_releases_lock(self):
        import importlib.util
        from unittest.mock import patch
        spec = importlib.util.spec_from_file_location("cascade_quick", TARGET)
        host = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host)
        self.addCleanup(Path(f"/tmp/cascade-{self.gpu}.lock").unlink, missing_ok=True)
        for cid, exc in (("a" * 64, subprocess.TimeoutExpired("docker", 2)),
                         ("b" * 64, SystemExit(143)), ("unexpected", KeyboardInterrupt())):
            removals = []

            def docker(*argv, **kwargs):
                if argv[0] == "run":
                    Path(argv[argv.index("--cidfile") + 1]).write_text(cid)
                    raise exc
                removals.append(argv)

            with patch.object(host, "docker", docker), self.assertRaises(type(exc)), host.gpu_lock(self.gpu):
                host.invoke(IMAGE, "demo", gpu=self.gpu, model=self.models)
            with host.gpu_lock(self.gpu):
                self.assertEqual(removals, [("container", "rm", "--force", cid)] if len(cid) == 64 else [])

    def test_entrypoint_preserves_product_stdout_and_status(self):
        script = TARGET.with_name("entrypoint.sh").read_text()
        for source, dest in (("/opt/cascade", "app"), ("/cache", "cache"), ("/results", "results")):
            script = script.replace(source, str(self.root / dest))
        app = self.root / "app/deployment/docker"
        app.mkdir(parents=True)
        script_path = self.root / "entry.sh"
        script_path.write_text(script)
        for name, data in (("python3", 'if [[ $1 == -I ]]; then echo integrity; exit "$GATE"; fi\necho "$3"; exit 17'),
                           ("cascade", 'printf "%s\\n" "$@"'),
                           ("app/deployment/docker/preflight.sh", 'echo "checking $*"; exit "$CHECK"')):
            path = self.root / name
            path.write_text("#!/bin/bash\n" + data + "\n")
            path.chmod(0o755)

        def entry(*args, gate=0, check=0):
            return subprocess.run(["/bin/bash", str(script_path), *args], capture_output=True, text=True,
                                  env=dict(PATH=str(self.root)+":/usr/bin:/bin", GATE=str(gate), CHECK=str(check)),
                                  timeout=5)

        self.assertEqual(entry().stdout, "doctor\n")
        for action in ("run", "serve"):
            result = entry(action, "--checkpoint", "a b")
            self.assertEqual(result.stdout, action + "\n--checkpoint\na b\n")
            self.assertIn(f"checking --entry {action} --checkpoint a b", result.stderr)
            self.assertEqual(entry(action, check=23).returncode, 23)
        for action in ("quick-plan", "quick-demo"):
            result = entry(action, check=23)
            self.assertEqual((result.stdout, result.returncode), (action+"\n", 17))
            self.assertEqual(result.stderr, "integrity\n")
            self.assertEqual(entry(action, gate=19).returncode, 19)


if __name__ == "__main__":
    unittest.main()
