"""CPU-only transport and launch-boundary checks."""
import hashlib
import io
from pathlib import Path
import tempfile
from unittest import TestCase, mock

from deployment.l40s import kit
from tools.practical_diagnostic_plan import G2, plan_cases
from tools.practical_launch import policy
from tools.practical_device import node_name


class Response(io.BytesIO):
    def geturl(self):
        return "https://pinned.example/file"


class Transport(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"weights"
        self.partial = self.path.with_name(".weights.part")
        self.url = "https://pinned.example/file"
        self.pin = dict(sha256=hashlib.sha256(b"abc").hexdigest(),bytes=3)

    def response(self,status,content,start):
        obj=Response(content)
        obj.status=status
        obj.headers={"Content-Range":"bytes %d-2/3"%start}
        return mock.patch.object(kit.urllib.request,"urlopen",return_value=obj)

    def test_resumed_range_and_reuse(self):
        self.partial.write_bytes(b"a")
        with self.response(206,b"bc",1) as get:
            kit.fetch(self.url,self.path,self.pin,False)
            self.assertEqual(get.call_args[0][0].get_header("Range"),"bytes=1-")
            kit.fetch(self.url,self.path,self.pin,True)
            self.assertEqual(get.call_count,1)
        self.assertEqual(self.path.read_bytes(),b"abc")
        self.assertFalse(self.partial.exists())

    def test_wrong_range_or_hash(self):
        self.partial.write_bytes(b"a")
        for status,content in [(206,b"bc"),(200,b"bad")]:
            with self.response(status,content,0),self.assertRaises(ValueError):
                kit.fetch(self.url,self.path,self.pin,False)
            self.assertFalse(self.path.exists())

    def test_server_ignoring_range_and_never_overwriting(self):
        self.partial.write_bytes(b"a")
        with self.response(200,b"abc",0):
            kit.fetch(self.url,self.path,self.pin,False)
        self.path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            kit.fetch(self.url,self.path,self.pin,False)
        self.assertEqual(self.path.read_bytes(),b"bad")

    def test_bundle_omissions(self):
        with mock.patch.object(kit,"KIT",self.path.parent):
            kit.save(kit.KIT/"release.json",dict(schema="cascade.rental.kit.v1",target="sm89",
                       files={},wheel="cascade_llm_runtime-0-py3-none-any.whl"))
            with self.assertRaises(ValueError):
                kit.release()

    def test_inert_site_and_mode_drift(self):
        cfg=kit.read(kit.KIT/"site.template.json")
        cfg["node"]=node_name()
        for mode in ("rental","direct","slurm","typo"):
            with self.assertRaises(ValueError):
                policy(dict(cfg,mode=mode),self.path.parent,{},1)
        self.assertEqual(len(plan_cases()),11)
        self.assertEqual(len(G2),7)
        self.assertEqual(plan_cases(matrix="g2"),G2)
        for family,scene in G2:
            self.assertEqual(plan_cases(family,scene),((family,scene),))
