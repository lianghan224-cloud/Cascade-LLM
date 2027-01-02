"""Run the localhost HTTP workload outside the measured service RSS/allocator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
import selectors
import subprocess
import sys
import threading

from .d3_capture import post


@contextmanager
def clients(port,timeout):
    env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1","PYTHONDONTWRITEBYTECODE":"1"}
    p=subprocess.Popen([sys.executable,"-u","-m",__name__ if __name__!="__main__" else "tools.d1_http_clients",
                        str(port),str(timeout)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
    try:
        def send(rows, *, refill=False):
            p.stdin.write(json.dumps({"rows":rows,"refill":refill})+"\n");p.stdin.flush()
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                if not sel.select(timeout*2+30):raise TimeoutError("HTTP client process did not finish")
            line=p.stdout.readline()
            if not line:raise RuntimeError("HTTP client process exited without outcomes")
            out=json.loads(line)
            if not isinstance(out,list) or len(out)!=len(rows)+int(refill):raise RuntimeError("incomplete HTTP response packet")
            return out
        yield send
    finally:
        p.stdin.close()
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        p.stdout.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("port",type=int);p.add_argument("timeout",type=float);a=p.parse_args()
    if not 0<a.port<65536 or a.timeout<=0:p.error("invalid loopback client bounds")
    url=f"http://127.0.0.1:{a.port}/v1/generate"
    with ThreadPoolExecutor(max_workers=64) as pool:
        for payload in sys.stdin:
            packet=json.loads(payload)
            rows=packet["rows"];refill=packet["refill"]
            if type(refill)!=bool:raise ValueError("invalid refill control")
            if not 0<len(rows)<=64:raise ValueError("too many requests per wave")
            barrier=threading.Barrier(len(rows))
            futures=[pool.submit(post,url,r,barrier,a.timeout) for r in rows]
            if refill:
                # Launch from the victim's HTTP terminal without awaiting the peers.
                if futures[0].result()["status"]!="cancelled":
                    raise ValueError("victim did not actually cancel")
                futures.append(pool.submit(post,url,rows[0],threading.Barrier(1),a.timeout))
            # Only return terminal IDs/tokens needed by the qualification; timing is D3.
            print(json.dumps([{k:v[k] for k in ("sample_id","request_id","status","token_ids","error")}
                              for v in (f.result() for f in futures)]),flush=True)


if __name__=="__main__":main()
