"""Inventory release-sensitive literals without importing any scanned source.

Use --inventory for a replay of the worktree; the default gate rejects new
production expressions or extra copies. Baseline edits require review.
"""
import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

BASELINE = 'docs/hardcoding/site-baseline.tsv'
SCANNER = 'tools/check_hardcoding.py'
SM = re.compile(r'(?<![a-z])(?:sm|compute)[_ -]?\d{2,3}\b|(?<![a-z])(?:rtx[ -]?)?(?:3090|4090|5090)|\b(?:v100|a100|h100|h200|l40s|b200)\b', re.I)
MODEL = re.compile(r'llama|qwen|olmoe|deepseek|mistral|gemma', re.I)
WIDTH = re.compile(r'(?:batch|width|n_req|max_active|num_req|row_count|n_rows|request_count|len\(request|len\(row)|^(?:b|n)$', re.I)
LENGTH = re.compile(r'length|context|seq_len|token|kv_len|page_size', re.I)
HARDWARE = re.compile(r'(?:^|_)sms?(?:_|$)|\bsm\b|arch|compute_cap|capability|device_name|device_cap|\bcap\b|supported_sm|target_sm|compiled_sm', re.I)
PROMOTE = re.compile(r'^(production|qualified|gpu_qualified|accepted|production_qualified|numerically_qualified|performance_qualified|validated|release_qualified)$', re.I)
QUALFIELD = re.compile(r'qualif|production|support_level|admission|release_status|validation_status|is_verified|is_validated|capability_level', re.I)
PROVIDER = re.compile(r'(?:native_flash|generic_cuda|tiered_streaming|cutlass_sm|gather_sdpa|qwen4_sim_private|_b[248](?:_|$))', re.I)
RAW = re.compile(r'sm[_ -]?\d{2,3}\b|compute_\d{2,3}|(?:llama|qwen|olmoe|deepseek)[-_. /a-z0-9]*|(?:batch(?:_size|_width)?|context(?:_length)?)\s*[:=]\s*\d+|(?:qualifi\w*|support_level|production)\W{1,7}(?:production|true|qualified)\b|native_flash_sdpa\S*|generic_cuda', re.I)

NATIVE_SOURCE = {'.c','.cc','.cpp','.cxx','.cu','.cuh','.h','.hh','.hpp'}
NATIVE_PRED = re.compile(r'\b(?:batch(?:_size|_width)?|request_count|context_length|seq_len|sm|target_sm)\s*(?:==|!=|<=|>=|<|>)\s*\d+\b',re.I)

def short(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()[:24]

def files(root):
    out = subprocess.check_output(['git','ls-files','-z'], cwd=root)
    return sorted(x.decode() for x in out.split(b'\0') if x)

def kind(path):
    if path == 'DOCKER_SOURCE_LAYOUT.json': return 'integrity-manifest'
    if path == SCANNER or path == BASELINE or path.startswith('docs/hardcoding/'):
        return 'control'
    if path.startswith('tests/'): return 'fixture'
    if path.startswith('benchmarks/') and Path(path).suffix not in ('.py','.sh','.cu','.h'): return 'fixture'
    if path.startswith(('docs/', 'reports/')) or path.endswith('.md'): return 'document'
    if path.endswith('.py'): return 'python'
    if Path(path).suffix in NATIVE_SOURCE | {'.sh','.json','.yaml','.yml','.toml','.env','.example'} or Path(path).name.startswith('Dockerfile'):
        return 'deployment'
    return 'data'

# Narrow domains: a request count is not len(tokens)/len(arbitrary tensors).
COUNT_SYMBOLS = frozenset('batch_size batch_width width n_req n_reqs n_requests num_req num_requests request_count row_count n_rows active_width'.split())
OWNER_SEQUENCES = frozenset('rows requests request_ids owners work_items seqs sequence_ids'.split())
MODEL_SYMBOLS = frozenset('model_type model_name family architecture'.split())


def symbol(node):
    return node.id if isinstance(node,ast.Name) else node.attr if isinstance(node,ast.Attribute) else None


def row_count(node):
    return (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='len'
            and len(node.args)==1 and not node.keywords and symbol(node.args[0]) in OWNER_SEQUENCES)

class Visitor(ast.NodeVisitor):
    def __init__(self):
        self.stack = []; self.out = []

    def emit(self, rule, node, expr):
        if not rule: return
        # AST dump omits offsets but includes literal values and expression structure.
        # The anchor excludes line numbers so an unrelated inserted line is not churn.
        signature = ast.dump(expr, annotate_fields=False, include_attributes=False)
        summary = ' '.join(ast.unparse(expr).split())
        self.out.append((node.lineno, '.'.join(self.stack) or '<module>', rule, short(signature), summary))

    def block(self,node):
        self.stack.append(node.name)
        if re.search(r'(?:B|_b|[Bb]atch_?)[1-9][0-9]*', node.name):
            self.emit('named-width-implementation',node,ast.Constant(value=node.name))
        self.generic_visit(node); self.stack.pop()
    visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = block

    def seed(self,tree):
        # Local, non-executing dependency summary. Include *all* eligible
        # writes (branches can rebind a name); never evaluate user code.
        self.bindings={}; self.route_defs={}; self.parameters={}
        def walk(node,scope):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                scope=scope+(node.name,)
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    args=node.args
                    self.parameters[scope]={p.arg for p in [*args.posonlyargs,*args.args,*args.kwonlyargs,
                        *([args.vararg] if args.vararg else []),*([args.kwarg] if args.kwarg else [])]}
            if isinstance(node,(ast.Assign,ast.AnnAssign)) and node.value is not None:
                targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                v=node.value
                # Keep lexical definitions for lookup/selector analysis separate from
                # the older literal comparison rules. Dict values are never executed.
                for t in targets:
                    if isinstance(t,ast.Name): self.route_defs.setdefault((scope,t.id),[]).append(v)
                # Only scalar/tuple literals, simple aliases, and simple
                # constructed strings. No call, import or dynamic evaluation.
                allowed=(ast.Name,ast.Load,ast.Attribute,ast.Constant,ast.Tuple,ast.Set,ast.List,
                         ast.BinOp,ast.Add,ast.JoinedStr,ast.FormattedValue)
                if all(isinstance(x,allowed) for x in ast.walk(v)):
                    for t in targets:
                        if isinstance(t,ast.Name):self.bindings.setdefault((scope,t.id),[]).append(v)
            for child in ast.iter_child_nodes(node):walk(child,scope)
        walk(tree,())
    def indirect(self,node):
        # A changing dependency must change the fingerprint even where
        # the comparison syntax and variable name stay identical.
        out={}
        def build(sym,depth):
            if depth==0:return
            for j in range(len(self.stack),-1,-1):
                vals=self.bindings.get((tuple(self.stack[:j]),sym),[])
                if vals:
                    for v in vals:
                        k=ast.dump(v,include_attributes=False)
                        if k in out:continue
                        out[k]=v
                        for a in ast.walk(v):
                            if isinstance(a,ast.Name):build(a.id,depth-1)
                    break
        for n in ast.walk(node):
            if isinstance(n,ast.Name):build(n.id,3)
        return [out[k] for k in sorted(out)]
    def alias_rule(self,node):
        source=ast.unparse(node)
        deps=self.indirect(node)
        if not deps:return
        ext=ast.Tuple(elts=[node]+deps,ctx=ast.Load())
        context=source+' '+' '.join(ast.unparse(v) for v in deps)
        literals=[s.value for s in ast.walk(ext) if isinstance(s,ast.Constant)]
        strs=[x for x in literals if type(x) is str]
        nums=[x for x in literals if type(x) is int]
        if HARDWARE.search(context) and (nums or any(SM.search(x) for x in strs)): rule='indirect-device-domain'
        elif re.search(r'\b(model_type|model_name|family|architecture)\b',context) and strs:rule='indirect-model-routing'
        elif WIDTH.search(context) and nums:rule='indirect-batch-bound'
        elif LENGTH.search(context) and nums:rule='indirect-token-bound'
        elif any(PROVIDER.search(x) for x in strs):rule='indirect-provider'
        else:return
        self.emit(rule,node,ext)


    def lookup_defs(self,expr,depth=3):
        """Direct syntax + at most three static name bindings, never evaluating calls.
        Follow the *definition* scope and stop at parameter shadowing. Union of
        possible local writes (conservative), not a CFG or interprocedural solver.
        """
        seen=set(); out=[]
        def walk(e,sc,remaining):
            stamp=(sc,ast.dump(e,include_attributes=False))
            if stamp in seen: return
            seen.add(stamp); out.append(e)
            if not remaining or not isinstance(e,ast.Name): return
            for i in range(len(sc),-1,-1):
                at=sc[:i]; values=self.route_defs.get((at,e.id),[])
                if values:
                    for v in values: walk(v,at,remaining-1)
                    return
                if e.id in self.parameters.get(at,()): return
        walk(expr,tuple(self.stack),depth)
        return out

    def dispatch_lookup(self,node,table,selector):
        tables=[d for d in self.lookup_defs(table) if isinstance(d,ast.Dict)]
        if not tables: return  # dynamic capability registration is not a literal dispatch table
        selectors=self.lookup_defs(selector)
        for d in tables:
            keys={type(k.value) for k in d.keys if isinstance(k,ast.Constant)}
            if int in keys and any(symbol(x) in COUNT_SYMBOLS or row_count(x) for x in selectors):
                rule='batch-dispatch-map'
            elif str in keys and any(symbol(x) in MODEL_SYMBOLS for x in selectors):
                rule='model-dispatch-map'
            else: continue
            # The lookup expression, source keys/values and bounded selector
            # provenance all contribute to the occurrence fingerprint.
            extra=([d] if d is not table else [])+selectors[1:]
            self.emit(rule,node,ast.Tuple(elts=[node,*extra],ctx=ast.Load()) if extra else node)

    def visit_Subscript(self,node):
        if isinstance(node.ctx,ast.Load): self.dispatch_lookup(node,node.value,node.slice)
        self.generic_visit(node)

    def visit_Compare(self,node):
        expr = ast.unparse(node)
        items = [i.value for i in ast.walk(node) if isinstance(i,ast.Constant)]
        strings = [x for x in items if isinstance(x,str)]
        nums = [x for x in items if type(x) is int]
        identifiers = ' '.join(sorted({x.id for x in ast.walk(node) if isinstance(x,ast.Name)} | {x.attr for x in ast.walk(node) if isinstance(x,ast.Attribute)}))
        if any(SM.search(x) for x in strings) or (HARDWARE.search(identifiers) and nums):
            rule = 'device-domain'
        elif any(MODEL.search(x) for x in strings) or (strings and re.search(r'\b(?:model_type|model_name|family|architecture)\b', identifiers)):
            rule = 'model-routing'
        elif any(PROVIDER.search(x) for x in strings): rule = 'provider-route'
        elif nums and (WIDTH.search(identifiers) or WIDTH.search(expr) or any(isinstance(x,ast.Name) and x.id in ('n','b','N','B') for x in ast.walk(node))): rule = 'batch-bound'
        elif nums and LENGTH.search(expr): rule = 'token-page-bound'
        else: rule = None
        if rule:
            self.emit(rule,node,node)
        else:
            # Preserve previously reviewed comparisons and their dependency
            # fingerprints. Broaden only the previously missed operand source.
            before=len(self.out); self.alias_rule(node)
            if len(self.out)==before:
                operands=[node.left,*node.comparators]
                sources=[self.lookup_defs(op) for op in operands]
                counts=[x for options in sources for x in options if row_count(x)]
                limits=[x for options in sources for x in options if isinstance(x,ast.Constant) and type(x.value) is int]
                if counts and limits:
                    extra=[x for options in sources for x in options[1:]]
                    self.emit('indirect-row-count',node,ast.Tuple(elts=[node,*extra],ctx=ast.Load()) if extra else node)
        self.generic_visit(node)

    def visit_For(self,node):
        # A capability table built by a loop is still a copied hardware domain.
        # Distinguish operation over a declared domain from a fresh literal list.
        if (isinstance(node.iter,(ast.Tuple,ast.List,ast.Set,ast.Dict)) and
                all(isinstance(x,(ast.Tuple,ast.List,ast.Set,ast.Dict,ast.Constant,ast.Load)) for x in ast.walk(node.iter))):
            vals=[x.value for x in ast.walk(node.iter) if isinstance(x,ast.Constant)]
            if any(isinstance(v,str) and SM.search(v) for v in vals) or (
                HARDWARE.search(ast.unparse(node.target)) and any(type(v) is int for v in vals)):
                self.emit('iterated-device-domain',node,node.iter)
        self.generic_visit(node)

    def visit_Match(self,node):
        for case in node.cases:
            vals=[c.value for c in ast.walk(case.pattern) if isinstance(c,ast.Constant)]
            subject=ast.unparse(node.subject)
            if not vals: continue
            if WIDTH.search(subject): rule='batch-bound'
            elif HARDWARE.search(subject) or any(SM.search(str(x)) for x in vals): rule='device-domain'
            elif any(MODEL.search(str(x)) for x in vals) or re.search(r'model_type|model_name|family',subject): rule='model-routing'
            else: continue
            expr=ast.Tuple(elts=[node.subject,case.pattern],ctx=ast.Load())
            self.emit(rule,case.pattern,expr)
        self.generic_visit(node)

    def visit_Constant(self,node):
        # CUDA translation units embedded as strings are executable, not docs.
        if isinstance(node.value,str) and ('__global__' in node.value or '__CUDA_ARCH__' in node.value):
            for offset,line in enumerate(node.value.splitlines()):
                if RAW.search(line) or NATIVE_PRED.search(line) or ('__CUDA_ARCH__' in line and re.search(r'\d',line)):
                    text=line.strip()
                    self.out.append((node.lineno+offset,'.'.join(self.stack) or '<module>','embedded-cuda',short(text),text))

    def visit_Call(self,node):
        name = ast.unparse(node.func)
        if isinstance(node.func,ast.Attribute) and node.func.attr=='get' and node.args:
            self.dispatch_lookup(node,node.func.value,node.args[0])
        if name.endswith(('startswith','endswith','fullmatch','match','isinstance')) and (
            MODEL.search(ast.unparse(node)) or PROVIDER.search(ast.unparse(node)) or SM.search(ast.unparse(node))):
            self.emit('dispatch-identity',node,node)
        for kw in node.keywords:
            if kw.arg: self.assignment(kw.arg,kw.value,kw)
        self.generic_visit(node)

    def assignment(self, name, value, node):
        if value is None: return
        vals = [c.value for c in ast.walk(value) if isinstance(c,ast.Constant)]
        strs = [x for x in vals if isinstance(x,str)]
        num = [x for x in vals if type(x) is int]
        if (QUALFIELD.search(name) or name in ('status','level','stage') and any(PROMOTE.fullmatch(x) for x in strs)) and (any(PROMOTE.fullmatch(x) for x in strs) or any(x is True for x in vals) or
            (not isinstance(value,ast.Constant) and re.search(r'\b(config|cfg|manifest|settings|args)\b',ast.unparse(value)))):
            rule = 'qualification-source'
        elif any(SM.search(x) for x in strs) and len(strs) <= 32 or HARDWARE.search(name) and num and isinstance(value,(ast.List,ast.Tuple,ast.Set,ast.Dict,ast.Constant)):
            rule = 'device-declaration'
        elif isinstance(value,(ast.Dict,ast.List,ast.Set,ast.Tuple)) and any(MODEL.search(x) or PROVIDER.search(x) for x in strs):
            rule='route-table'
        else: return
        # Bind the target as well as expression, so moving a constant to a
        # different field cannot reuse the reviewed occurrence.
        expr = ast.Tuple(elts=[ast.Constant(value=name),value],ctx=ast.Load())
        self.emit(rule,node,expr)

    def visit_Return(self,node):
        if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str) and PROMOTE.fullmatch(node.value.value):
            self.emit('qualification-source',node,node.value)
        self.generic_visit(node)

    def visit_Assign(self,node):
        for target in node.targets: self.assignment(ast.unparse(target),node.value,node)
        self.generic_visit(node)
    def visit_AnnAssign(self,node):
        self.assignment(ast.unparse(node.target),node.value,node); self.generic_visit(node)
    def visit_Dict(self,node):
        for key,val in zip(node.keys,node.values):
            if isinstance(key,ast.Constant) and isinstance(key.value,str): self.assignment(key.value,val,key)
        self.generic_visit(node)

def findings(path, src):
    tag = kind(path)
    if tag in ('data','control','integrity-manifest'): return []
    if path.endswith('.py'):
        tree = ast.parse(src,filename=path)
        v=Visitor(); v.seed(tree); v.visit(tree)
        return sorted(v.out)
    rows = []
    for n,line in enumerate(src.splitlines(),1):
        if not line.strip() or line.lstrip().startswith('#') and Path(path).suffix not in NATIVE_SOURCE: continue
        if RAW.search(line) or (Path(path).suffix in NATIVE_SOURCE and (NATIVE_PRED.search(line) or ('__CUDA_ARCH__' in line and any(c.isdigit() for c in line)))):
            summary=line.strip()
            rows.append((n,'<text>','text-reference',short(summary),summary))
    return rows

def collect(root):
    report=[]; tracked=files(root)
    for path in tracked:
        if kind(path) in ('control','data','integrity-manifest'): continue
        p=root/path
        if not p.is_file(): raise ValueError('missing tracked input: '+path)
        for line,scope,rule,digest,expr in findings(path,p.read_text(encoding='utf8')):
            report.append(dict(path=path,line=line,scope=scope,rule=rule,digest=digest,expr=expr))
    return tracked, report

def key(row):
    return (row['path'], row['scope'], row['rule'], row['digest'])

def tracked_counts(root):
    counts=collections.Counter()
    for n,line in enumerate((root/BASELINE).read_text().splitlines(),1):
        if line.startswith('#'):continue
        fields=line.split('\t')
        if len(fields)!=7 or not fields[5].strip() or not fields[6].strip(): raise ValueError('bad baseline line '+str(n))
        k=tuple(fields[:4])
        if k in counts: raise ValueError('duplicate baseline '+str(k))
        counts[k]=int(fields[4])
        if counts[k]<1:raise ValueError('invalid count '+str(k))
    return counts

def check(root,rows):
    counts=tracked_counts(root)
    observed=collections.Counter(key(r) for r in rows if kind(r['path']) in ('python','deployment'))
    diff=observed-counts
    errors=[]
    for r in rows:
        k=key(r)
        if diff[k]:
            errors.append(r);diff[k]-=1
    return errors

def inventory(root,tracked,rows):
    """Static import/literal-path edges, not dynamic call or branch coverage."""
    from importlib.util import resolve_name
    mods={f[:-3].replace('/','.').removesuffix('.__init__'):f for f in tracked if f.endswith('.py')}
    rev=collections.defaultdict(set)
    paths=set(tracked)
    for f in tracked:
        if kind(f) in ('integrity-manifest','data','document') or f.endswith('.tsv'): continue
        source=(root/f).read_text(encoding='utf8')
        # Exact repository-relative path operands in scripts/workflows/build files.
        for target in re.findall(r'(?:tools|deployment|scripts|configs|docker|layer_streaming)/[\w./-]+',source):
            if target in paths and f!=target: rev[target].add(f)
        if not f.endswith('.py'):continue
        mod=f[:-3].replace('/','.')
        pack=mod.rpartition('.')[0]
        for n in ast.walk(ast.parse(source,filename=f)):
            if isinstance(n,ast.Import): keys=[a.name for a in n.names]
            elif isinstance(n,ast.ImportFrom):
                try: base=resolve_name('.'*n.level+(n.module or ''),pack) if n.level else n.module or ''
                except (ValueError,ImportError):continue
                keys=[base]+[base+'.'+a.name for a in n.names]
                if f.startswith('tools/') and not n.level:keys+=['tools.'+base]
            else:continue
            for k in keys:
                if k in mods and mods[k]!=f:rev[mods[k]].add(f)
    def nearby(f):
        if f.startswith('tests/test_'):return 0,[f]
        todo={f};seen={f}
        for i in range(1,4):
            nxt={y for x in todo for y in rev[x]}-seen
            tests=sorted(y for y in nxt if y.startswith('tests/test_'))
            if tests:return i,tests
            seen.update(nxt);todo=nxt
        return None,[]
    details={}
    for f in tracked:
        hops,tests=nearby(f)
        details[f]=dict(role=kind(f),static_consumers=sorted(rev[f]),test_hops=hops,test_leads=tests)
    notes={}
    for line in (root/BASELINE).read_text().splitlines():
        if not line or line.startswith('#'):continue
        fields=line.split('\t')
        notes[tuple(fields[:4])]=fields[5:7]
    for r in rows:
        # Test import edges do not execute a branch. Unknown must remain explicit.
        f=details[r['path']]
        r['consumer_evidence']='STATIC_FILE_EDGE' if f['static_consumers'] else 'NO_STATIC_CALLER_IDENTIFIED'
        r['branch_test_evidence']='UNVERIFIED_STATIC_TEST_LEADS' if f['test_leads'] else 'UNVERIFIED_NO_STATIC_TEST_LEAD'
        r['task_and_disposition']=notes.get(key(r),['fixture' if kind(r['path'])=='fixture' else 'reference' if kind(r['path'])=='document' else 'UNREVIEWED',''])
    return dict(files=details,hits=rows)


def main(argv=None):
    par=argparse.ArgumentParser()
    par.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    par.add_argument('--inventory',type=Path)
    par.add_argument('--strict-inventory',action='store_true',help='release audit: reject unused frozen allowances as well as new sites')
    opts=par.parse_args(argv)
    tracked,rows=collect(opts.root)
    if opts.inventory:
        opts.inventory.write_text(json.dumps(inventory(opts.root,tracked,rows),ensure_ascii=False,indent=1)+'\n')
    errors=check(opts.root,rows)
    for r in errors: print('{path}:{line} {scope} {rule} {expr}'.format(**r)[:450],file=sys.stderr)
    print(f'tracked={len(tracked)} findings={len(rows)} unreviewed={len(errors)}')
    if opts.strict_inventory:
        seen=collections.Counter(key(r) for r in rows if kind(r['path']) in ('python','deployment'))
        obsolete=tracked_counts(opts.root)-seen
        for k,count in sorted(obsolete.items()): print('stale',*k,count,file=sys.stderr)
        print('unused_occurrences='+str(sum(obsolete.values())))
        if obsolete:return 1
    return int(bool(errors))

if __name__=='__main__': raise SystemExit(main())
