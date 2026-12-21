"""Qwen4 private B1 software transfer accounting. Does not touch a device.

Bytes refer to tensor payloads, not bus counters. The diagnostic sink is appended
once a step succeeds or fails. No diagnostics are emitted inside a CUDA stream.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

SIZE_FIELDS = ('planned_bytes', 'submitted_bytes', 'completed_bytes', 'unknown_bytes',
               'unsubmitted_bytes', 'cpu_alias_bytes', 'unused_prefetch_bytes',
               'submitted_copies', 'completed_copies', 'logical_expert_bytes',
               'unique_expert_bytes', 'hit_bytes', 'miss_bytes', 'expert_reloads')


class TransferLedger:
    def __init__(self, mode, *, output=None, detail=False, run_id=None):
        if mode not in ('sim', 'cuda') or type(detail) is not bool:
            raise ValueError('invalid ledger mode')
        self.mode, self.detail = mode, detail
        self.path = Path(output) if output is not None else None
        if detail and self.path is None:
            raise ValueError('diagnostic ledger needs an output directory')
        self.run_id = run_id or uuid4().hex
        self.steps = self.failed_steps = self.serial = 0
        self.context = None
        self.totals = defaultdict(Counter)
        self.layer = -1
        if self.detail:
            self._json = self.path / 'transfers.jsonl'
            self._csv = self.path / 'bytes_by_step.csv'
            # Existing evidence is never appended to or replaced by a new run.
            self._json.touch(exist_ok=False)
            with self._csv.open('x', newline='') as f:
                csv.writer(f).writerow(('run_id','mode','step','request_id','phase',
                    'position','tokens','status','layer','group','direction','domain',*SIZE_FIELDS))

    def begin(self, request_id, phase, position, tokens):
        if self.context is not None:
            raise RuntimeError('overlapping B1 transfer ledger steps')
        if phase not in ('prefill','decode','mixed','unspecified'):
            raise ValueError('unrecognized transfer phase')
        self.context = dict(run_id=self.run_id, mode=self.mode, step=self.steps,
            request_id=request_id, phase=phase, position=position, tokens=tokens)
        self.layer, self.ops, self.routes = -1, [], []

    def op(self, group, direction, n, stream, *, slot=None, generation=None,
           prefetch=False, cpu_alias=False, expert=None):
        if self.context is None or type(n) is not int or n <= 0:
            raise RuntimeError('transfer outside a step or invalid byte count')
        self.serial += 1
        domain = ('cpu_alias' if cpu_alias else 'cpu_simulated') if self.mode=='sim' else 'software_device'
        rec = dict(kind='copy', layer=self.layer, group=group, direction=direction,
            domain=domain, bytes=n, slot=slot, slot_generation=generation,
            ticket=self.serial, expert=expert, stream=stream, prefetch=prefetch,
            consumed=False, attempted=False, submitted=False, completed=False,
            proof=None)
        self.ops.append(rec)
        return rec

    @staticmethod
    def copy(rec, call, *, blocking=False):
        rec['attempted'] = True
        result = call()
        if rec['domain']=='cpu_alias':
            rec['proof']='cpu_alias_no_transfer'
            return result
        rec['submitted'] = True
        if blocking or rec['domain']=='cpu_simulated':
            rec['completed'] = True
            rec['proof'] = 'blocking_return' if rec['domain']=='software_device' else 'cpu_copy_return'
        return result

    @staticmethod
    def prove(rec, proof):
        if rec is not None and rec['submitted'] and not rec['completed']:
            rec['completed'], rec['proof'] = True, proof

    def witness(self, stream=None):
        # Bind to already-submitted calls, never future enqueues or other runs.
        ops = tuple(r for r in self.ops if r['submitted'] and not r['completed']
                    and (stream is None or r['stream']==stream)) if self.context else ()
        return lambda proof: [self.prove(r, proof) for r in ops]

    def route(self, layer, ids, logical_count, expert_bytes):
        if self.context is None or len(set(ids))!=len(ids) or logical_count<len(ids):
            raise ValueError('route group is not a validated expert union')
        rec = dict(kind='route_group',layer=layer,group='routed_expert_demand',
            direction='logical',domain='demand',slot=None,slot_generation=None,ticket=None,
            expert_bytes=expert_bytes,logical_expert_bytes=logical_count*expert_bytes,
            unique_expert_bytes=len(ids)*expert_bytes,hit_bytes=0,miss_bytes=0,expert_reloads=0)
        if self.detail:
            rec.update(ordered_unique_expert_ids=list(ids),hit_expert_ids=[],miss_expert_ids=[])
        self.routes.append(rec)
        return rec

    def access(self, rec, eid, hit):
        k='hit' if hit else 'miss'
        rec[k+'_bytes']+=rec['expert_bytes']
        if self.detail:
            rec[k+'_expert_ids'].append(eid)

    def finish(self, success):
        if self.context is None:
            raise RuntimeError('no active ledger step')
        ctx = dict(self.context,status='succeeded' if success else 'failed')
        groups = defaultdict(Counter)
        for r in self.ops:
            n=r['bytes']; alias = r['domain']=='cpu_alias' and r['proof']=='cpu_alias_no_transfer'
            unknown = r['attempted'] and not r['completed'] and not alias
            r.update(planned_bytes=n, submitted_bytes=n*int(r['submitted']),
                completed_bytes=n*int(r['completed']), unknown_bytes=n*int(unknown),
                unsubmitted_bytes=n*int(not r['attempted']),
                cpu_alias_bytes=n*int(alias),
                unused_prefetch_bytes=n*int(r['completed'] and r['prefetch'] and not r['consumed']),
                submitted_copies=int(r['submitted']),completed_copies=int(r['completed']))
        for r in (*self.ops,*self.routes):
            key=(r['layer'],r['group'],r['direction'],r['domain'])
            groups[key].update({f:r[f] for f in SIZE_FIELDS if f in r})
        for (_,g,d,domain),values in groups.items():
            self.totals[g,d,domain].update(values)
        if self.detail:
            with self._json.open('a') as f:
                for r in (*self.ops,*self.routes):
                    f.write(json.dumps(dict(ctx,**r),separators=(',',':'))+'\n')
            with self._csv.open('a',newline='') as f:
                writer=csv.writer(f)
                for key,values in sorted(groups.items()):
                    writer.writerow((*ctx.values(),*key,*(values[f] for f in SIZE_FIELDS)))
        self.steps+=1
        self.failed_steps+=int(not success)
        self.context=None
        self.ops, self.routes = [], []

    def summary(self):
        return dict(schema='qwen4-transfer-v1', run_id=self.run_id,mode=self.mode,
            steps=self.steps,failed_steps=self.failed_steps,detailed=self.detail,
            physical_pcie_bytes=None, scope='software tensor payloads, not physical PCIe traffic',
            groups=[dict(group=g,direction=d,domain=domain,**v)
                    for (g,d,domain),v in sorted(self.totals.items())])
