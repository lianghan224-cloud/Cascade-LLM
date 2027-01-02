import json
import os
import hashlib
import subprocess
import shutil
import tempfile
import unittest
from pathlib import Path

from deployment.docker.preflight_manifest import (
    verify_deployment_input, entry_manifest_arg, expected_uuid, preflight_reserves, preflight_entry)
from layer_streaming.entry_manifest import NATIVE
from tools.make_manifest_tiny_checkpoint import fixture

class DeploymentManifest(unittest.TestCase):
    def test_real_artifact_and_relocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); _, path=fixture(root/"weights")
            data=json.loads(path.read_text()); data["profile"]=NATIVE
            data["native"]={"sm":"sm89","max_context":128,"workspace_mib":31}
            data["limits"].update(gpu_weight_budget_mib=123,pinned_budget_mib=17,safety_margin_mib=11)
            path.write_text(json.dumps(data))
            args=["--execution-manifest",str(path)]
            result=verify_deployment_input(args,model_root=root,source_root=root)
            self.assertEqual(result["target"],"sm89")
            self.assertEqual(preflight_reserves(result),tuple(x*1024**2 for x in (165,17,17)))
            copied=root/"other";shutil.copytree(path.parent,copied)
            moved=verify_deployment_input(["--execution-manifest",str(copied/path.name)],model_root=root,source_root=root)
            self.assertEqual(result["checkpoint_sha256"],moved["checkpoint_sha256"])
            self.assertNotEqual(result["checkpoint"],moved["checkpoint"])
            config=copied/"tiny"/"config.json"
            config.write_text(config.read_text()+" ")
            with self.assertRaises(ValueError):
                verify_deployment_input(["--execution-manifest",str(copied/path.name)],model_root=root,source_root=root)
            with self.assertRaisesRegex(ValueError,"outside"):
                verify_deployment_input(args,model_root=copied,source_root=root)
    def test_preflight_uses_same_strict_manifest_command_as_public_entry(self):
        from contextlib import redirect_stderr
        import io
        from unittest.mock import patch
        from layer_streaming.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); _, path=fixture(root)
            data=json.loads(path.read_text());data.update(profile=NATIVE,native={"sm":"sm89","max_context":128,"workspace_mib":32})
            path.write_text(json.dumps(data))
            flags=["--execution-manifest",str(path)]
            cases=(("serve",["--port","not-a-port"]),("serve",["--port","65536"]),
                   ("run",[]),("benchmark",["--requests","req","--output","out","--unknown-field","1"]))
            for command,rest in cases:
                actual=[command,*flags,*rest]
                with self.subTest(actual=actual),redirect_stderr(io.StringIO()),patch(
                        "deployment.docker.preflight_manifest.verify_deployment_input",
                        side_effect=AssertionError("hashed payload before argument rejection")):
                    with self.assertRaises(SystemExit) as before:preflight_entry(actual,model_root=root,source_root=root)
                    with self.assertRaises(SystemExit) as api:main(actual)
                    self.assertEqual((before.exception.code,api.exception.code),(2,2))
            for port in (0,8123):
                receipt=preflight_entry(["serve",*flags,"--port",str(port)],model_root=root,source_root=root)
                self.assertEqual((receipt["listen_port"],receipt["command"],receipt["manifest_schema"]),
                                 (port,"serve",data["schema"]))

    def test_legacy_worksheet_does_not_inherit_smoke_minima_and_pins_match_image_lock(self):
        from deployment.docker.preflight_manifest import locked_torch_version
        for kind in ("explicit_legacy_hardware_only","explicit_legacy_compatibility"):
            self.assertEqual(preflight_reserves({"kind":kind}),(None,None,None))
        self.assertEqual(preflight_reserves({"kind":"explicit_legacy_smoke"}),tuple(n*1024**2 for n in (8192,600,24576)))
        with self.assertRaises(ValueError): preflight_reserves({"kind":"undeclared"})
        root=Path(__file__).resolve().parents[1]; locked=(root/"requirements.lock").read_text()
        self.assertIn("torch=="+locked_torch_version(root/"requirements.lock"),locked.splitlines())
        with tempfile.TemporaryDirectory() as tmp:
            lock=Path(tmp)/"requirements.lock"
            for content in ("", "torch>=2", "torch==2.1\ntorch==2.2"):
                lock.write_text(content)
                with self.assertRaises(ValueError): locked_torch_version(lock)
    def test_arg_boundaries(self):
        self.assertEqual(entry_manifest_arg(["serve","--port","8123","--execution-manifest=x"]),"x")
        self.assertEqual(entry_manifest_arg(["run","--execution-manifest","x"]),"x")
        for a in ([],["--execution-manifest"],["--execution-manifest="],["--execution-manifest=x","--execution-manifest","y"]):
            with self.assertRaises(ValueError):
                entry_manifest_arg(a)
        self.assertEqual(expected_uuid("GPU-12345678-AAAA-bbbb-1234-123456789abc"),"GPU-12345678-aaaa-bbbb-1234-123456789abc")
        for value in ("GPU-REPLACE","GPU-1","MIG-12345678-aaaa-bbbb-1234-123456789abc"):
            with self.assertRaises(ValueError):expected_uuid(value)

    def test_legacy_recipe_is_explicit_and_checks_its_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); checkpoint=root/"weights";checkpoint.mkdir()
            source=root/"src"; (source/"configs").mkdir(parents=True)
            (source/"deployment"/"docker").mkdir(parents=True)
            content=b"frozen smoke fixture"
            (checkpoint/"weight.bin").write_bytes(content)
            (source/"configs"/"llama8b-smoke.json").write_text(json.dumps({"checkpoint":str(checkpoint)}))
            (source/"deployment"/"docker"/"MODEL_SHA256SUMS").write_text(
                hashlib.sha256(content).hexdigest()+"  weight.bin\n")
            result=verify_deployment_input(["--legacy-smoke"],model_root=root,source_root=source)
            self.assertEqual(result["kind"],"explicit_legacy_smoke")
            self.assertEqual(result["qualification"],"environment_only")
            (checkpoint/"weight.bin").write_bytes(b"changed")
            with self.assertRaises(subprocess.CalledProcessError):
                verify_deployment_input(["--legacy-smoke"],model_root=root,source_root=source)
            with self.assertRaises(SystemExit):
                verify_deployment_input([],model_root=root,source_root=source)

    def test_actual_legacy_command_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); _,manifest=fixture(root/"fixture")
            data=json.loads(manifest.read_text())
            ckpt=manifest.parent/"tiny"; policy=root/"legacy.json"
            policy.write_text(json.dumps({"schema":"cascade.legacy.preflight.v1","checkpoints":{str(ckpt):data["checkpoint_sha256"]}}))
            opts={"model_root":root,"source_root":root,"legacy_policy":policy}
            for command in ("chat","validate","run","benchmark","serve"):
                receipt=preflight_entry([command,"--checkpoint",str(ckpt)],**opts)
                self.assertEqual(receipt["qualification"],"environment_only")
            config=root/"legacy-entry.json"
            for command in ("run","benchmark"):
                from contextlib import redirect_stderr
                import io
                value=str(ckpt) if command=="run" else [str(ckpt)]
                config.write_text(json.dumps({"checkpoint":value}))
                self.assertIn(str(ckpt),preflight_entry([command,"--config",str(config)],**opts)["checkpoints"])
                config.write_text(json.dumps({"checkpoint":value,"unknown_experiment_option":1}))
                with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as exc:
                    preflight_entry([command,"--config",str(config)],**opts)
                self.assertEqual(exc.exception.code,2)
            receipt=preflight_entry(["quantize","--input",str(ckpt)],**opts)
            self.assertEqual(receipt["checkpoints"],{str(ckpt):data["checkpoint_sha256"]})
            with self.assertRaises(ValueError):
                preflight_entry(["chat","--execution-manifest",str(manifest)],**opts)
            with self.assertRaises(ValueError):
                preflight_entry(["chat","--checkpoint",str(ckpt)],model_root=root,source_root=root)
            with self.assertRaises(ValueError):
                preflight_entry(["qualify"],**opts)
            policy.write_text(json.dumps({"schema":"cascade.legacy.preflight.v1","checkpoints":{}}))
            self.assertEqual(preflight_entry(["qualify"],**opts)["kind"],"explicit_legacy_hardware_only")
            with self.assertRaises(ValueError):
                preflight_entry(["validate","--checkpoint",str(ckpt)],**opts)

    def test_entrypoint_shell_forwards_same_actual_command(self):
        root=Path(__file__).resolve().parents[1]
        script=(root/"deployment/docker/entrypoint.sh").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); app=p/"app"; tools=p/"bin"; tools.mkdir()
            shell=app/"deployment"/"docker";shell.mkdir(parents=True)
            log=p/"events"
            # Replace only absolute container paths; never run NVIDIA tools.
            for old,new in (("/opt/cascade",str(app)),("/cache/",str(p/"cache")+"/"),("/results",str(p/"results"))):
                script=script.replace(old,new)
            launcher=p/"entrypoint.sh"; launcher.write_text(script)
            for name,target in (("python3",tools/"python3"),("cascade",tools/"cascade"),("preflight",shell/"preflight.sh")):
                target.write_text("#!/bin/bash\nprintf '%s:' "+name+" >> \"$TRACE\"\nprintf '%s|' \"$@\" >> \"$TRACE\"\nprintf '\\n' >> \"$TRACE\"\n")
                target.chmod(0o755)
            env=dict(os.environ,PATH=str(tools)+os.pathsep+os.environ["PATH"],TRACE=str(log),CASCADE_RUN_PREFLIGHT="1")
            for args in (["chat","--checkpoint","a"],["serve","--execution-manifest","b","--port","8123"]):
                log.write_text("")
                subprocess.run(["bash",str(launcher),*args],check=True,env=env)
                observed=log.read_text()
                self.assertTrue(observed.startswith("python3:"))
                self.assertIn("preflight:--entry|"+"|".join(args)+"|",observed)
                self.assertIn("cascade:"+"|".join(args)+"|",observed)

    def test_escaped_checkpoint_child_is_refused_before_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); models=root/"models"; models.mkdir()
            _,manifest=fixture(models)
            data=json.loads(manifest.read_text()); data["profile"]=NATIVE
            data["native"]={"sm":"sm89","max_context":128,"workspace_mib":31}
            manifest.write_text(json.dumps(data))
            outside=root/"outside";outside.write_bytes(b"not a model payload")
            (models/"tiny"/"outside-tokenizer.json").symlink_to(outside)
            with self.assertRaisesRegex(ValueError,"outside"):
                verify_deployment_input(["--execution-manifest",str(manifest)],model_root=models,source_root=root)
