"""Offline wire controls. Feed exactly the bytes seen by the loopback client."""
import io
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from layer_streaming.service import sse_event
from tools import entry_probe as entry
from tools import replay_validation_service as replay


def token(owner=1, value=7):
    return sse_event("token", {"request_id":owner,"token_id":value})


def done(n=1, reason="length"):
    return sse_event("done", dict(status="finished",finish_reason=reason,output_tokens=n))


class Delivery(unittest.TestCase):
    def replay(self,wire,*,strict=True):
        with patch.object(replay,"build_opener") as client:
            client.return_value.open.return_value = io.BytesIO(wire)
            return replay.replay_one("http://127.0.0.1/",dict(id="sample",input_ids=[1]),1,seed=0,
                    max_new_tokens=1,eos_ids=[],timeout=1,cancel_after_first=False,strict=strict)

    def test_strict_ordinary_terminal_and_dynamic_cancellation(self):
        self.assertEqual(self.replay(token()+done())["status"],"finished")
        cancelled = sse_event("done",dict(status="cancelled"))
        for prefix in (b"", token()):
            self.assertEqual(self.replay(prefix+cancelled)["status"],"cancelled")
        for bad in (token(2)+done(),token(True)+done(),token(value=True)+done(),token(value=-1)+done(),
                    token()+done()*2,
                    done(0)+token(),token()+done(2),token(),token()+done(reason="eos"),
                    token()+done()+b"event: done\n",sse_event("token",{"token_id":7})+done()):
            with self.subTest(bad=bad):
                self.assertTrue(self.replay(bad)["status"].startswith("transport_error:"))
        self.assertNotEqual(self.replay(token(2)+done(),strict=False)["status"],"finished")

    def test_benchmark_uses_real_length_reason_and_all_delivered_tokens(self):
        import threading
        from tools import d3_capture
        def run(wire):
            with patch.object(d3_capture,"build_opener") as client:
                client.return_value.open.return_value=io.BytesIO(wire)
                return d3_capture.post("http://127.0.0.1/",dict(input_ids=[1],id="fixture",max_new_tokens=1),
                                       threading.Barrier(1),1)
        result=run(token(12)+done())
        self.assertEqual((result["request_id"],result["status"],result["finish_reason"]),(12,"finished","length"))
        for bad in (token(12)+done(1,"eos"),token(12)+done(2),token(12)+token(13)+done(2),
                    token(12)+sse_event("done",{"status":"finished"}),token(12)+done()+done()):
            with self.subTest(bad=bad):
                self.assertEqual(run(bad)["status"],"http_error")

    def test_archived_streams_must_reproduce_token_owner_and_reason(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            req=[{"request_id":0},{"request_id":9},{}]
            data=dict(rows=[[7]]*3,finish_reasons=["length"]*3,streams={})
            for i,owner in enumerate((0,9,10)):
                path=folder/f"stream-{i}.sse"
                wire=token(owner)+done()
                path.write_bytes(wire)
                data["streams"][path.name]=hashlib.sha256(wire).hexdigest()
            self.assertEqual(entry.verify_streams(folder,req,data),data["streams"])
            with self.assertRaisesRegex(RuntimeError,"missing"):
                entry.verify_streams(folder,req,dict(data,finish_reasons=["length"]))
            for bad in (token(1)+done(),token(10,8)+done(),token(10)+done(reason="eos"),
                        wire+b"\n",wire+done()):
                with self.subTest(bad=bad),self.assertRaises((ValueError,RuntimeError)):
                    path.write_bytes(bad)
                    entry.verify_streams(folder,req,data)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                entry.verify_streams(folder,req,data)
