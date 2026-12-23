"""Physical target selection from a checked artifact; no driver, dlopen or GPU."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from layer_streaming.providers.cutlass import provider as p
from layer_streaming.providers.cutlass.artifact import ArtifactReceipt, target_library

class TargetSelection(unittest.TestCase):
    def test_build_and_load_agree_per_target_but_do_not_qualify(self):
        for sm in (80,86,89,90):
            self.assertEqual(p._default_library(sm), target_library(Path(p.__file__).with_name("_build"), sm))
        self.assertEqual(p._default_library(), p._default_library(86))
        for sm in (True, "80",81,None):
            with self.assertRaises(ValueError): p._default_library(sm)

    def test_wrong_real_target_closed_before_dlopen_even_if_filename_matches(self):
        receipt=ArtifactReceipt("0"*64,80,2,"actual ELF listing",12)
        fd=Mock()
        with patch.object(Path,"is_file",return_value=True), patch.object(p,"open_verified",return_value=(fd,"/proc/fd/11",receipt)),patch.object(p.ctypes,"CDLL",side_effect=AssertionError("dlopen before target guard")):
            with self.assertRaisesRegex(ValueError,"does not match verified binary"):
                p.CutlassW8A16Provider("libcascade_cutlass_sm86.so",target_sm=86)
            with self.assertRaisesRegex(ValueError,"does not match verified binary"):
                p.CutlassW8A16Provider()  # default path means the legacy target, not arbitrary ELF.
        self.assertEqual(fd.close.call_count,2)
