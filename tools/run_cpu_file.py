"""Guarded explicit-file CPU runner; never use this as CUDA qualification."""
import argparse,datetime,hashlib,importlib.util,json,os,socket,sys,threading,time,traceback,unittest
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('module');p.add_argument('--out',required=True);p.add_argument('--collect-only',action='store_true');p.add_argument('--method',action='append',default=[])
p.add_argument('--loopback',action='store_true')
args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=False)
repo=Path(__file__).resolve().parents[1];test=repo/'tests'/(args.module+'.py');assert test.is_file() and test.parent==repo/'tests'
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1';assert os.environ['PYTHONDONTWRITEBYTECODE']=='1';assert os.environ['PYTHONPATH']==str(repo)
sys.path.insert(0,str(repo));violations=[];codes={};current=None;production_calls={};source_hashes={};trace_truncated=False
result=dict(module=args.module,test_file=str(test),test_sha256=hashlib.sha256(test.read_bytes()).hexdigest(),pid=os.getpid(),python=sys.executable,argv=sys.argv,cwd=os.getcwd(),status='FAIL',test_ids=[],executed_ids=[],per_test=[])
def deny(label):
 violations.append(dict(boundary=label,test_id=current,traceback=''.join(traceback.format_stack())));raise KeyboardInterrupt('REAL_CUDA_OR_NETWORK_PROHIBITED: '+label)
def blocker(label):
 def blocked(*a,**k):return deny(label)
 return blocked
if args.loopback:
 if args.method or args.collect_only or args.module not in json.loads((repo/'tests/cpu_profiles.json').read_bytes())['loopback']:
  p.error('loopback requires full discovery of a declared HTTP module')
else:
 for name in ['connect','connect_ex']:setattr(socket.socket,name,blocker(name))
 socket.getaddrinfo=blocker('getaddrinfo')
def audit(event,values):
 if args.loopback and event in ('socket.getaddrinfo','socket.bind','socket.connect','socket.sendto','socket.sendmsg'):
  endpoint=values[0] if event=='socket.getaddrinfo' else values[1]
  host=endpoint[0] if isinstance(endpoint,tuple) else endpoint
  if host not in ('127.0.0.1','::1',b'127.0.0.1',b'::1'):deny('non-loopback '+event)
 if event=='ctypes.dlopen' and any(x in str(values[0]).lower() for x in ['libcuda','nvrtc','nvidia','nvml']):deny(event+str(values[0]))
 if event=='open' and isinstance(values[0],(str,bytes,os.PathLike)) and os.fsdecode(values[0]).startswith((str(Path.home() / 'models') + os.sep)):deny('real model assets')
def profile(frame,event,arg):
 global trace_truncated
 if event=='call':
  code=frame.f_code
  if code in codes:deny(codes[code])
  if code.co_filename.endswith('/generic_cuda/paged_attention.py') and code.co_name in ['_module','_launch_attention','append_kv']:deny('real generic launch')
  if code.co_filename.endswith('/kv/cuda_writer.py') and code.co_name in ['append_kv','_module','launch_append','_load_module']:deny('real Native writer launch')
  if code.co_filename.endswith('/generic_cuda/nvrtc.py') and code.co_name in ['__init__','_load_nvrtc','_compile','_load','launch']:deny('NVRTC/Driver')
  filename=code.co_filename
  if filename.startswith(str(repo/'layer_streaming')+'/'):
   key=(current,filename,code.co_firstlineno,code.co_name,threading.current_thread().name)
   if key in production_calls:production_calls[key]+=1
   elif len(production_calls)<100000:
    production_calls[key]=1
    if filename not in source_hashes:source_hashes[filename]=hashlib.sha256(Path(filename).read_bytes()).hexdigest()
   else:trace_truncated=True
 if event=='c_call' and getattr(arg,'__name__','').startswith('_cuda_') and getattr(arg,'__name__','')!='_cuda_isInBadFork':deny('torch C CUDA')
 return profile
try:
 import torch
 if args.loopback:
  if torch.version.cuda is not None or not torch.__version__.endswith('+cpu'):deny('requires CPU-only torch')
  result['loopback_only']=True
 assert not torch.cuda.is_initialized()
 for name in ['_lazy_init','init','is_available','device_count','current_device','set_device','get_device_name','get_device_properties','get_device_capability','current_stream','default_stream','stream','device','Event','Stream','synchronize','mem_get_info','memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved','get_allocator_backend','is_current_stream_capturing','empty_cache','ipc_collect']:
  original=getattr(torch.cuda,name,None)
  if hasattr(original,'__code__'):codes[original.__code__]='original torch.cuda.'+name
  if original is not None:
   blocked=blocker('torch.cuda.'+name)
   if name in ('Stream','Event'):
    # Dynamo checks the class at import time. An inert type, never a real CUDA subclass.
    from torch._streambase import _StreamBase, _EventBase
    base=_StreamBase if name=='Stream' else _EventBase
    blocked=type('Blocked'+name,(base,),{'__new__':staticmethod(blocked)})
   setattr(torch.cuda,name,blocked)
 # These are synthetic environmental answers, never device queries.
 torch.cuda.is_available=lambda:False;torch.cuda.device_count=lambda:0
 for name in ['_cuda_init','_cuda_getDeviceCount','_cuda_setDevice','_cuda_getDevice','_cuda_getDeviceProperties']:
  if hasattr(torch._C,name):setattr(torch._C,name,blocker(name))
 sys.addaudithook(audit);sys.setprofile(profile);threading.setprofile(profile)
 name='tests.'+args.module;spec=importlib.util.spec_from_file_location(name,test);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
 if args.method:
  assert len(args.method)==len(set(args.method)), "Duplicate method selector"
  suite=unittest.TestSuite()
  for selector in args.method:
   class_name,sep,method_name=selector.partition('.')
   assert sep and class_name.isidentifier() and method_name.isidentifier() and method_name.startswith('test_'), selector
   cls=vars(module).get(class_name)
   assert isinstance(cls,type) and issubclass(cls,unittest.TestCase) and cls.__module__==name, selector
   assert callable(vars(cls).get(method_name)), selector
   suite.addTest(cls(method_name))
 else:
  suite=unittest.defaultTestLoader.loadTestsFromModule(module)
 def flat(s):
  for x in s:
   if isinstance(x,unittest.TestSuite):yield from flat(x)
   else:yield x
 cases=list(flat(suite));ids=[x.id() for x in cases];assert len(ids)==len(set(ids));assert all(type(x).__module__==name for x in cases), 'Imported TestCase rediscovery'
 result['test_ids']=ids;result['module_file']=module.__file__
 if not ids:raise ValueError('Empty test module: '+args.module)
 if args.collect_only:result.update(status='COLLECTED_NOT_EXECUTED',tests_run=0)
 else:
  class Recorded(unittest.TextTestResult):
   def startTest(self,t):
    global current
    current=t.id();result['executed_ids'].append(current);super().startTest(t)
   def stopTest(self,t):
    global current
    # A failing subTest is recorded by unittest against its sub-ID, not the
    # registered method. Keep the method outcome alongside the raw traceback.
    if not result['per_test'] or result['per_test'][-1]['id']!=current:
     result['per_test'].append(dict(id=current,status='INCOMPLETE'))
    super().stopTest(t);current=None
   def addSuccess(self,t):result['per_test'].append(dict(id=t.id(),status='PASS'));super().addSuccess(t)
   def addFailure(self,t,e):result['per_test'].append(dict(id=t.id(),status='FAIL',traceback=self._exc_info_to_string(e,t)));super().addFailure(t,e)
   def addError(self,t,e):result['per_test'].append(dict(id=t.id(),status='ERROR',traceback=self._exc_info_to_string(e,t)));super().addError(t,e)
   def addSkip(self,t,reason):result['per_test'].append(dict(id=t.id(),status='SKIP',reason=reason));super().addSkip(t,reason)
  r=unittest.TextTestRunner(verbosity=2,resultclass=Recorded).run(suite)
  result.update(status='PASS' if r.wasSuccessful() and not r.skipped and not r.expectedFailures and not violations and result['executed_ids']==ids and result['per_test']==[dict(id=x,status='PASS')for x in ids] else ('PARTIAL' if r.wasSuccessful() else 'FAIL'),tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped),expected_failures=len(r.expectedFailures),unexpected_successes=len(r.unexpectedSuccesses))
 import layer_streaming
 result['source_file']=layer_streaming.__file__;assert Path(layer_streaming.__file__).resolve()==repo/'layer_streaming/__init__.py';assert not torch.cuda.is_initialized()
 result['loaded_production_modules']={k:dict(file=v.__file__,sha256=hashlib.sha256(Path(v.__file__).read_bytes()).hexdigest()) for k,v in list(sys.modules.items()) if k.startswith('layer_streaming') and getattr(v,'__file__',None) and Path(v.__file__).is_file()}
except BaseException as e:result['primary_error']=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc());traceback.print_exc()
finally:
 sys.setprofile(None);threading.setprofile(None)
 trace=[dict(active_test_window=k[0],file=k[1],first_line=k[2],function=k[3],thread=k[4],calls=v,source_sha256=source_hashes[k[1]]) for k,v in production_calls.items()]
 trace_file=out/'production-calls.json';trace_file.write_text(json.dumps(dict(scope='Actual Python Host function calls; worker associations identify the active test time window, not causal branch/line coverage or GPU execution',truncated=trace_truncated,calls=trace),indent=2))
 result['production_call_trace']=dict(path=str(trace_file),sha256=hashlib.sha256(trace_file.read_bytes()).hexdigest(),entries=len(trace),truncated=trace_truncated)
 result['guard_violations']=violations;(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result.get(k) for k in ['module','status','pid','tests_run','failures','errors','skipped']}))
sys.exit(0 if result['status'] in ['PASS','COLLECTED_NOT_EXECUTED'] else 1)
