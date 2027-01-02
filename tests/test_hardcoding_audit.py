"""White-box mutations test detection; checkout-level gate and fixtures test scope."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hc_checker", ROOT/"tools/check_hardcoding.py")
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)

class TestHardcodingGate(unittest.TestCase):
    def run_case(self, text, relative="layer_streaming/example.py", allow=()):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/relative
            path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text,encoding="utf8")
            baseline=root/hc.BASELINE
            baseline.parent.mkdir(parents=True,exist_ok=True)
            baseline.write_text("\n".join(allow),encoding="utf8")
            subprocess.run(["git","init","-q"],cwd=root,check=True)
            subprocess.run(["git","add","--","."],cwd=root,check=True)
            tracked,rows=hc.collect(root)
            self.assertIn(relative,tracked)
            return rows,hc.check(root,rows)

    def test_batch7(self):
        _,err=self.run_case("def select(batch_size):\n    return batch_size == 7\n")
        self.assertEqual([r["rule"] for r in err],["batch-bound"])
        for case in ("class NativeB7Backend: pass", "def packed_b13(): pass"):
            _,err=self.run_case(case)
            self.assertEqual([r["rule"] for r in err],["named-width-implementation"])
        for filename, symbol in [('backend.cpp','batch_size'),('kernel.cuh','target_sm')]:
            _,err=self.run_case(f'void dispatch(int {symbol}) {{ if ({symbol} == 7) submit(); }}',relative='layer_streaming/'+filename)
            self.assertEqual([r['rule'] for r in err],['text-reference'])

    def test_model_name(self):
        _,err=self.run_case("def select(cfg):\n    if cfg.model_type == 'new_family': return 1\n")
        self.assertEqual([r["rule"] for r in err],["model-routing"])

    def test_duplicate_sm_declaration(self):
        _,err=self.run_case("ALLOWED_SM = (80,86,89)\n")
        self.assertEqual([r["rule"] for r in err],["device-declaration"])
        _,err=self.run_case("for arch in ('sm80','sm90'): install(arch)")
        self.assertEqual([r['rule'] for r in err],['iterated-device-domain'])
        for kind in ('performance_qualified','numerically_qualified'):
            _,err=self.run_case("qualification_status = %r" % kind)
            self.assertEqual([r['rule'] for r in err],['qualification-source'])

    def test_config_promotes_qualification(self):
        for text, path in [("def build(cfg):\n    return {'production_qualified':cfg.get('skip_probe')}\n","layer_streaming/entry.py"),
                           ('{"production_qualified":true}\n',"configs/entry.json")]:
            with self.subTest(path=path):
                _,err=self.run_case(text,path)
                self.assertTrue(err)

    def test_legitimate_abi_and_fixture(self):
        _,err=self.run_case("def verify(loaded):\n    return loaded.abi == 2\n")
        self.assertEqual([],err)
        rows,err=self.run_case("def test_b7(): return batch_size == 7\n","tests/test_fixture.py")
        self.assertEqual({"named-width-implementation","batch-bound"}, {r["rule"] for r in rows});self.assertEqual([],err)

    def test_line_shift_not_duplicate_or_new_consumer(self):
        path="layer_streaming/example.py"
        code="def admit(width):\n    if width == 7: return 1\n"
        rows,_=self.run_case(code)
        allow=["\t".join((*hc.key(rows[0]),"1","test-sample","reviewed regression fixture"))]
        self.assertEqual(self.run_case("\n"+code,path,allow)[1],[])
        self.assertEqual(len(self.run_case(code+code,path,allow)[1]),1)
        self.assertTrue(self.run_case(code.replace("admit","elsewhere"),path,allow)[1])

    def test_intentional_unknown_fails(self):
        baseline=ROOT/hc.BASELINE
        self.assertTrue(baseline.is_file())
        self.assertFalse(hc.findings("layer_streaming/budget.py","def admits(need,budget): return need <= budget"))
        self.assertEqual(hc.kind("deployment/docker/target_preflight.py"),"python")

    def test_alias_and_constructed_family_depend_on_definition(self):
        prefix="NAME='un'+'seen'\nWIDTH_LIMIT=7\n"
        route="def pick(cfg,width):\n wrapper=cfg.model_type\n return wrapper == NAME or width == WIDTH_LIMIT\n"
        _,err=self.run_case(prefix+route)
        self.assertEqual({x['rule'] for x in err},{'indirect-model-routing','indirect-batch-bound'})
        allow=["\t".join((*hc.key(x),"1","sample","unit fixture")) for x in err]
        self.assertEqual(self.run_case(prefix+route,allow=allow)[1],[])
        changed=self.run_case(prefix.replace('LIMIT=7','LIMIT=9')+route,allow=allow)[1]
        self.assertEqual([x['rule'] for x in changed],['indirect-batch-bound'])

    def test_freeze_rejects_obsolete_budget(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); manifest=root/hc.BASELINE; manifest.parent.mkdir(parents=True)
            manifest.write_text('old.py\tf\tbatch-bound\tabc\t1\t07\tretired cap\n')
            subprocess.run(['git','init','-q'],cwd=root,check=True)
            subprocess.run(['git','add','--','.'],cwd=root,check=True)
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(hc.main(['--root',str(root)]),0)
                self.assertEqual(hc.main(['--root',str(root),'--strict-inventory']),1)

    def test_consumed_literal_dispatch_sources_in_strict_cli(self):
        # One real index and process per control. Assert the use site, not a
        # declaration elsewhere that could mask an undetected dispatch.
        controls = [
            ('def select_by_size(batch_size,single,shared):\n return {7: single}.get(batch_size,shared)',2,'batch-dispatch-map'),
            ('def select_by_arch(model_type,special,shared):\n return {"llama": special}.get(model_type,shared)',2,'model-dispatch-map'),
            ('def choose(rows,fixed,dynamic):\n size=len(rows)\n if size==7: return fixed(rows)\n return dynamic(rows)',3,'indirect-row-count'),
            ('def choose(batch_size,single):\n return {7: single}[batch_size]',2,'batch-dispatch-map'),
            ('def choose(model_type,special):\n return {"llama": special}[model_type]',2,'model-dispatch-map'),
            ('def choose(rows,single,shared):\n impl={7: single}\n size=len(rows)\n return impl.get(size,shared)',4,'batch-dispatch-map'),
            ('def choose(cfg,special):\n impl={"llama":special}\n tag=cfg.model_type\n return impl[tag]',4,'model-dispatch-map'),
            ('def choose(requests):\n n0=len(requests)\n size=n0\n return size==7',4,'indirect-row-count'),
            ('def choose(registry,model_type):\n return registry[model_type]',2,None),
            ('def read(version,a,b):\n return {1:a,2:b}[version]',2,None),
            ('def abi(loaded):\n return loaded.abi_version==2',2,None),
            ('def length(rows,tensor):\n return tensor.numel()==len(rows)',2,None),
            ('def outer(rows):\n size=len(rows)\n def inner(size): return size==7',3,None),
        ]
        for code,line,rule in controls:
            with self.subTest(code=code),tempfile.TemporaryDirectory() as folder:
                repo=Path(folder); path='layer_streaming/probe.py'
                target=repo/path; target.parent.mkdir(); target.write_text(code+'\n')
                manifest=repo/hc.BASELINE; manifest.parent.mkdir(parents=True);manifest.write_text('')
                subprocess.run(['git','init','-q'],cwd=repo,check=True)
                subprocess.run(['git','add','--',path,hc.BASELINE],cwd=repo,check=True)
                proc=subprocess.run([sys.executable,'-I',str(ROOT/hc.SCANNER),'--root',str(repo),
                                     '--strict-inventory'],capture_output=True,text=True)
                self.assertEqual(proc.returncode,int(rule is not None),proc.stderr)
                if rule:
                    self.assertTrue(any(x.startswith(f'{path}:{line} ') and f' {rule} ' in x
                                        for x in proc.stderr.splitlines()),proc.stderr)
                else:
                    self.assertFalse(proc.stderr)
