"""Isolated loopback release smoke. Run from a directory outside the source checkout."""
import argparse, json, os, re, signal, subprocess, sys, time, selectors
from urllib.request import Request,build_opener,ProxyHandler
from pathlib import Path
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--cli',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
 p.add_argument('--legacy',action='store_true');p.add_argument('--log',type=Path,required=True)
 a=p.parse_args(); root=a.fixture.resolve();data=json.loads((root/'requests.json').read_text())
 expected=json.loads((root/'hf_expected.json').read_text())
 args=(['--mode','single','--device','cpu','--checkpoint',str(root/'tiny'),'--top-k','1','--max-active','3',
        '--max-batch-size','3','--max-queued','12','--page-count','24','--prefill-chunk-tokens','8'] if a.legacy else
       ['--execution-manifest',str(root/'manifest.json')])
 clean=os.environ.copy();clean.pop('PYTHONPATH',None);clean.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
      CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
 # Process group only for this throwaway service and its CLI child, never touch an existing service.
 with a.log.open('w') as log:
    proc=subprocess.Popen([str(a.cli.resolve()),'serve',*args,'--port','0'],stdout=log,stderr=log,
                          env=clean,start_new_session=True)
    op=build_opener(ProxyHandler({}))
    try:
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            m=re.search(r'SSE listening on 127\.0\.0\.1:(\d+)',a.log.read_text())
            if m:break
            if proc.poll() is not None:raise RuntimeError("service startup failed; see "+str(a.log))
            time.sleep(.1)
        else:raise TimeoutError("service did not publish its actual ephemeral port")
        url='http://127.0.0.1:'+m.group(1);identity=None
        if not a.legacy:
            with op.open(url+'/healthz',timeout=10) as rsp:identity=json.load(rsp)['identity']
        rows=[]
        for payload in data:
            req=Request(url+'/v1/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with op.open(req,timeout=30) as rsp:wire=rsp.read().decode()
            tokens=[];done=False
            for ev in wire.strip().split('\n\n'):
                header,raw=ev.splitlines()[:2];v=json.loads(raw.partition(':')[2])
                if header=='event: token':tokens.append(v['token_id'])
                elif header=='event: done':done=v.get('status')=='finished'
                elif header=='event: error':raise RuntimeError(v)
            if not done: raise RuntimeError("missing terminal event")
            rows.append(tokens)
        if rows!=expected:raise RuntimeError('greedy tokens differ from independent HF')
        print(json.dumps({'kind':'legacy_rollback' if a.legacy else 'candidate','transport':'real_loopback',
             'identity':identity,'rows':rows,'evidence':'CPU_ONLY','log':a.log.name}))
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10)
if __name__=='__main__':main()
