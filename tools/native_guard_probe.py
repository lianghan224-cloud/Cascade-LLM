"""Check that the guarded runner blocks the new writer before it touches a device."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        (work/"tests").mkdir()
        (work/"tools").mkdir()
        shutil.copy2(root/"tools/run_cpu_file.py",work/"tools")
        shutil.copytree(root/"layer_streaming",work/"layer_streaming",symlinks=True)
        (work/"tests/test_writer_tripwire.py").write_text("""
import unittest
from layer_streaming.kv.cuda_writer import NativeCUDAKVWriter

class Tripwire(unittest.TestCase):
    def test_writer(self):
        writer=NativeCUDAKVWriter(0,"sm89")
        # No valid device or payload is provided even when the guard is broken.
        writer.append_kv(None)
""")
        result=subprocess.run([sys.executable,"tools/run_cpu_file.py","test_writer_tripwire","--out","probe"],
            cwd=work,env=dict(os.environ,PYTHONPATH=d,CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,text=True)
        doc=json.loads((work/"probe/result.json").read_text())
        labels=[x["boundary"] for x in doc["guard_violations"]]
        print(json.dumps(dict(expected="deny before entering writer",rc=result.returncode,blocked=labels)))
        if result.returncode==0 or labels!=["real Native writer launch"]:
            raise SystemExit("writer guard not active")


if __name__=="__main__":
    main()
