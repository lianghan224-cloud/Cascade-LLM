"""Actual host entry test. No fake model, no network, no GPU queries."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tests.entry_manifest_fixture import fixture,body,hf_ids
from layer_streaming.entry_manifest import load_manifest,checkpoint_digest,serve_manifest,execute_requests,command_main
from layer_streaming.entry_errors import rejection

class UnifiedEntry(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.model,self.path=fixture(self.root)
    def test_cli_benchmark_and_reference(self):
        bodies=[body([1,3,6]),body([3,5,9,15]),body([7,11])]
        requests=self.root/'requests.json';requests.write_text(json.dumps(bodies))
        outputs=[]
        for cmd in ('run','benchmark'):
            target=self.root/(cmd+'.json')
            self.assertEqual(command_main(cmd,['--execution-manifest',str(self.path),'--requests',str(requests),'--output',str(target)]),0)
            outputs.append(json.loads(target.read_text()))
        for out in outputs:
            self.assertEqual([r['token_ids'] for r in out['results']],
                             [hf_ids(self.model,b['prompt_tokens'],3) for b in bodies])
            self.assertGreaterEqual(out['observation']['peak_batch_width'],2)
            self.assertGreater(out['observation']['dispatch']['total_calls'],0)
            self.assertEqual(out['identity']['qualification'],'cpu_reference_only')
        self.assertEqual(outputs[0]['identity'],outputs[1]['identity'])
    def test_budget_rejected_before_forward_and_service_still_usable(self):
        def check(svc,identity):
            with self.assertRaises(ValueError) as err:svc.submit_body(body([1]*130),0.0)
            self.assertEqual(rejection(err.exception),'invalid_input')
            self.assertEqual(svc.scheduler.kv_runtime.profile_stats()['provider_routing_summary']['total_calls'],0)
            result=execute_requests(svc,identity,[body([2,4])]);self.assertTrue(result['observation']['ready'])
            self.assertEqual(svc.scheduler.kv_runtime.page_pool.allocated_pages,0)
        serve_manifest(load_manifest(self.path),on_ready=check)
    def test_unknown_profile_duplicate_json_changed_payload_and_config_rejected(self):
        data=json.loads(self.path.read_text())
        for change,reason in (({'profile':'fallback'},'unsupported'),({'limits':{'page_size':True}},'integer'),
                              ({'checkpoint_sha256':'0'*64},'identity')):
            self.path.write_text(json.dumps(dict(data,**change)))
            with self.assertRaisesRegex(ValueError,reason):load_manifest(self.path)
        self.path.write_text('{"profile":"x","profile":"y"}')
        with self.assertRaisesRegex(ValueError,'duplicate'):load_manifest(self.path)
        self.path.write_text(json.dumps(data));m=load_manifest(self.path)
        p=m.checkpoint/'model.safetensors'
        with p.open('ab') as f:f.write(b'x')
        with self.assertRaisesRegex(ValueError,'changed'):serve_manifest(m,on_ready=lambda *args:self.fail('forward'))

    def test_modified_manifest_cannot_substitute_checkpoint_or_executor(self):
        from dataclasses import replace
        m=load_manifest(self.path)
        for v in (replace(m,sha256='0'*64),replace(m,profile='native_varlen_research'),replace(m,checkpoint=self.root)):
            with self.assertRaisesRegex(ValueError,'fields changed'):serve_manifest(v,on_ready=lambda *x:self.fail("executed"))
