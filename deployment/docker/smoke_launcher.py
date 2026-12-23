import os,sys,json,subprocess,time,hashlib,traceback
from pathlib import Path
from smoke_contract import validate_smoke_report
out=Path(os.environ['SMOKE_OUTPUT_DIR']); records=[]; error=None; code=1
commands=[['/opt/cascade/deployment/docker/preflight.sh','--legacy-smoke'],
          [sys.executable,'-m','layer_streaming.cli','run','--config',
           '/opt/cascade/configs/llama8b-smoke.json','--output',str(out/'run_report.json')]]
try:
 for i,argv in enumerate(commands):
  started=time.time()
  with (out/f'{i}.stdout').open('wb') as stdout,(out/f'{i}.stderr').open('wb') as stderr:
   child=subprocess.Popen(argv,cwd='/opt/cascade',stdout=stdout,stderr=stderr)
   rec=dict(argv=argv,pid=child.pid,cwd='/opt/cascade',started=started,uuid=os.environ.get('AUTHORIZED_GPU_UUID'));records.append(rec)
   (out/'commands.json').write_text(json.dumps(records,indent=2))
   rec['exit_code']=child.wait();rec['seconds']=time.time()-started
  (out/'commands.json').write_text(json.dumps(records,indent=2))
  assert rec['exit_code']==0,rec
 report=json.loads((out/'run_report.json').read_text())
 validate_smoke_report(report)
 code=0
except BaseException as e:
 error=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())
finally:
 status=dict(status='BASE_MODEL_SMOKE_PASS_ONLY' if code==0 else 'FAIL',error=error,dense_fast_path='NOT_QUALIFIED',full_logits_persistence='NOT_PROVIDED_BY_CLI',numerical_qualification='NOT_RUN',cleanup_proof='NOT_VERIFIED',commands=records)
 temp=out/'status.json.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(out/'status.json')
 (out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name not in ['SHA256SUMS','launcher.stdout','launcher.stderr']))
print(out)
sys.exit(code)
