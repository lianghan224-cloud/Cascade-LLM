"""CPU-only public manifest command parity; failure before model or listener."""
from contextlib import redirect_stderr,redirect_stdout
from io import StringIO
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from layer_streaming.cli import main
from tests.entry_manifest_fixture import fixture

class ManifestCommandRejection(unittest.TestCase):
    def test_all_public_commands_reject_device_conflict_and_budget_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,mp=fixture(root)
            base=json.loads(mp.read_text())
            changes=({"native":{"sm":"sm89","max_context":64,"workspace_mib":16}},
                     {"limits":{**base["limits"],"max_active":1,"max_batch_size":3}})
            for change in changes:
                mp.write_text(json.dumps({**base,**change}))
                receipts=[]
                for command in ("run","benchmark","serve"):
                    args=[command,"--execution-manifest",str(mp)]
                    if command!="serve":args+=["--requests",str(root/"does-not-exist"),"--output",str(root/"unused")]
                    err=StringIO()
                    with patch("layer_streaming.entry_manifest.serve_manifest",side_effect=AssertionError("started after refusal")),redirect_stderr(err),redirect_stdout(StringIO()):
                        self.assertEqual(main(args),2)
                    receipts.append(json.loads(err.getvalue()))
                self.assertEqual(receipts,[receipts[0]]*3)
                self.assertEqual(receipts[0]["code"],"invalid_input")
                self.assertFalse((root/"unused").exists())
