"""Authorization/driver contracts only. No CUDA, NVML or scheduler access."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import qualification_common as common
from tools import qualify_generic_decode as entry
from tools.practical_device import active, limits


UID = "GPU-01234567-89ab-cdef-0123-456789abcdef"
PCI = "00000000:C1:00.0"
NAME = "test GPU"


class PortableIdentity(unittest.TestCase):
    def setUp(self):
        def apply(patcher):
            self.addCleanup(patcher.stop)
            return patcher.start()

        self.env = apply(patch.dict(os.environ, {
            "CASCADE_DEVICE_BINDING": "explicit", "CUDA_VISIBLE_DEVICES": UID,
            "CASCADE_GPU_AUTHORIZED": "yes", "ALLOCATED_GPU_UUID": UID,
        }, clear=True))
        self.binding = dict(mode="direct", session_id="a"*32, node="sample", uuid=UID,
                            pci=PCI, minor="5", name=NAME, sm="sm86", visible=UID,
                            policy_sha256="b"*64, authorization={"basis":"allocated"},
                            limits={"min_free_mib":4096})
        self.active = apply(patch("tools.practical_device.active", return_value=self.binding))
        self.driver = apply(patch.object(entry, "gpu_driver_id", return_value={
            "gpu_uuid":UID[4:].replace("-", ""), "pci":"0000:c1:00.0", "driver_version":12010}))
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 1
        self.cuda.get_device_capability.return_value = (8, 6)
        self.cuda.get_device_name.return_value = NAME
        self.cuda.get_device_properties.return_value.total_memory = 1024
        self.framework = SimpleNamespace(
            cuda=self.cuda, __version__="2.4.1+cu121", version=SimpleNamespace(cuda="12.1"),
            device=lambda d: SimpleNamespace(type="cuda", index=int(d.split(":")[-1])))
        self.target = SimpleNamespace(sm="sm86", matches=lambda pair: pair == (8, 6))
        apply(patch.object(common, "torch", self.framework))
        apply(patch.object(common, "git_revision", return_value="test"))
        self.smi = apply(patch.object(common, "_run_nvidia_smi"))

    def capture(self, processes=("", None)):
        self.smi.side_effect = [(f"7, {UID}, {NAME}, 999, 24576, 0, 0", None), processes]
        snapshot = common.capture_cuda_environment(".")
        for call in self.smi.call_args_list:
            self.assertIn("--id=" + UID, call.args[0])
        return snapshot

    def test_authorized_full_uuid(self):
        self.assertEqual(entry.gpu(self.framework, self.target).index, 0)
        self.active.assert_called_once_with(os.environ)
        self.driver.assert_called_once_with()
        self.cuda.set_device.assert_called_once_with(0)

    def test_real_authorization_validation_and_lost_heartbeat(self):
        self.active.side_effect = active
        record = dict(self.binding, schema="cascade.native.device.v1", uid=7,
                      issued_at=100, limits=limits({}), authorization={
                          "basis":"approved", "uuids":[UID], "allow_direct":True, "evidence_sha256":"d"*64})
        raw = json.dumps(record).encode()
        self.env.update(CASCADE_DEVICE_BINDING=str(Path.cwd()/"binding.json"),
                        CASCADE_DEVICE_SHA256=hashlib.sha256(raw).hexdigest())
        metadata = SimpleNamespace(st_uid=7, st_mode=0o600, st_mtime=101)
        with (patch.object(os, "getuid", create=True, return_value=7),
              patch("tools.practical_device.node_name", return_value="sample"),
              patch("tools.practical_device.time.time", return_value=102),
              patch.object(Path, "is_file", return_value=True),
              patch.object(Path, "is_symlink", return_value=False),
              patch.object(Path, "stat", return_value=metadata),
              patch.object(Path, "read_bytes", return_value=raw)):
            self.assertEqual(entry.gpu(self.framework, self.target).index, 0)
            metadata.st_mtime = 0
            with self.assertRaisesRegex(ValueError, "heartbeat"):
                entry.gpu(self.framework, self.target)
        self.cuda.set_device.assert_called_once_with(0)

    def test_legacy_numeric_only(self):
        del self.env["CASCADE_DEVICE_BINDING"]
        with self.assertRaises(ValueError):
            entry.gpu(self.framework, self.target)
        self.env["CUDA_VISIBLE_DEVICES"] = "3"
        self.assertEqual(entry.gpu(self.framework, self.target).index, 0)
        self.active.assert_not_called()

    def test_no_numeric_fallback_after_failed_authorization(self):
        self.env["CUDA_VISIBLE_DEVICES"] = "0"
        self.active.side_effect = ValueError("expired")
        with self.assertRaisesRegex(ValueError, "expired"):
            entry.gpu(self.framework, self.target)
        with self.assertRaisesRegex(ValueError, "expired"):
            common.capture_cuda_environment(".")
        self.cuda.device_count.assert_not_called()
        self.smi.assert_not_called()

    def test_reject_partial_multiple_or_changed_selectors(self):
        for visible in ("", UID[:12], "0,1", UID+",0", "MIG-"+UID, UID[:-1]+"0"):
            with self.subTest(visible=visible), self.assertRaises(ValueError):
                self.env["CUDA_VISIBLE_DEVICES"] = self.binding["visible"] = visible
                entry.gpu(self.framework, self.target)
        self.cuda.device_count.assert_not_called()

    def test_wrong_driver_card_or_architecture(self):
        for changes in ({"gpu_uuid":"1"*32}, {"pci":"0000:C2:00.0"}):
            with patch.dict(self.driver.return_value, changes), self.assertRaises(ValueError):
                entry.gpu(self.framework, self.target)
        for changes in ({"sm":"sm89"}, {"name":"another GPU"}):
            with patch.dict(self.binding, changes), self.assertRaises(ValueError):
                entry.gpu(self.framework, self.target)
        self.cuda.get_device_capability.return_value = (8, 9)
        with self.assertRaisesRegex(ValueError, "SM86"):
            entry.gpu(self.framework, self.target)
        self.cuda.get_device_capability.return_value = (8, 6)
        self.cuda.device_count.return_value = 2
        with self.assertRaises(ValueError):
            entry.gpu(self.framework, self.target)
        self.cuda.set_device.assert_not_called()

    def test_direct_and_rental_never_claim_scheduler_reservation(self):
        for mode in ("direct", "rental"):
            self.binding["mode"] = mode
            if mode == "rental":
                self.env.update(SLURM_JOB_ID="17", SLURM_JOB_GPUS="5")
            record = self.capture()
            self.assertEqual(record["device_binding"], self.binding)
            self.assertEqual(record["driver_identity"], self.driver.return_value)
            self.assertFalse(record["reservation_evidence_present"])
            self.assertIsNone(record["reservation_evidence"]["scheduler"])
            self.assertTrue(common.qualification_admission(record)[0])
            self.assertFalse(common.qualification_admission(record, require_reservation=True)[0])

    def test_scheduler_ordinal_zero_can_map_to_another_physical_index(self):
        self.env.update(SLURM_JOB_ID="17", SLURM_JOB_GPUS="5", CUDA_VISIBLE_DEVICES="0")
        self.binding.update(mode="slurm", visible="0")
        record = self.capture()
        self.assertEqual(record["selected_physical_gpu"]["index"], 7)
        self.assertEqual(record["reservation_evidence"]["scheduler"], "slurm")
        self.assertTrue(common.qualification_admission(record, require_reservation=True)[0])

    def test_missing_process_evidence_or_busy_card_blocks_admission(self):
        for processes in (("", "query failed"), (f"{UID}, 42, [N/A], task", None),
                          (f"{UID}, {os.getpid()+1}, 64, task", None)):
            with self.subTest(processes=processes):
                record = self.capture(processes)
                self.assertFalse(record["exclusive_snapshot"])
                self.assertFalse(common.qualification_admission(record)[0])
