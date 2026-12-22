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
               'unique_expert_bytes', 'hit_bytes', 'miss_bytes', 'expert_reloads','resident_hit_bytes')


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
        self.evidence_error = None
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
        self.running, self.pending = defaultdict(Counter), {}

    def begin_batch(self,request_ids,phase,positions,lengths):
        """One physical transfer tick with its ordered owner spans.

        Shared bytes belong to the tick: never duplicate them as per-request
        transfers, physical PCIe counters, or completed transactions.
        """
        ids,pos,lens=tuple(request_ids),tuple(positions),tuple(lengths)
        if (not ids or len(ids)!=len(set(ids)) or not len(ids)==len(pos)==len(lens)
                or any(type(x) is not int for x in (*ids,*pos,*lens))
                or any(x<0 for x in pos) or any(x<1 for x in lens)):
            raise ValueError("invalid multi-owner transfer ledger spans")
        self.begin(None,phase,None,sum(lens))
        self.context.update(batch_width=len(ids),request_ids=ids,positions=pos,query_lengths=lens)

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
        if self.detail:
            self.ops.append(rec)
        else:
            # No per-copy history in timing mode. Retain only in-flight tickets
            # that still require the caller's existing stream/event evidence.
            rec['_scope']=(group,direction,domain)
            stats=self.running[rec['_scope']]
            stats.update(planned_bytes=n,unsubmitted_bytes=n)
        return rec

    def copy(self, rec, call, *, blocking=False):
        rec['attempted'] = True
        n=rec['bytes']
        if not self.detail:
            stats=self.running[rec['_scope']]
            stats.update(unsubmitted_bytes=-n,unknown_bytes=n)
        result = call()
        if rec['domain']=='cpu_alias':
            rec['proof']='cpu_alias_no_transfer'
            if not self.detail: stats.update(unknown_bytes=-n,cpu_alias_bytes=n)
            return result
        rec['submitted'] = True
        if not self.detail:
            stats.update(submitted_bytes=n,submitted_copies=1)
            self.pending[rec['ticket']]=rec
        if blocking or rec['domain']=='cpu_simulated':
            self.prove(rec, 'blocking_return' if rec['domain']=='software_device' else 'cpu_copy_return')
        return result

    def prove(self, rec, proof):
        if rec is not None and rec['submitted'] and not rec['completed']:
            if not self.detail:
                if self.context is None or self.pending.pop(rec['ticket'],None) is not rec:
                    return  # a sealed failed step cannot acquire a later step's proof
                n=rec['bytes']
                stats=self.running[rec['_scope']]
                stats.update(unknown_bytes=-n,completed_bytes=n,completed_copies=1)
                if rec['prefetch'] and not rec['consumed']:
                    stats['unused_prefetch_bytes']+=n
            rec['completed'], rec['proof'] = True, proof

    def use(self, rec):
        if not self.detail and rec['completed'] and rec['prefetch'] and not rec['consumed']:
            self.running[rec['_scope']]['unused_prefetch_bytes']-=rec['bytes']
        rec['consumed']=True

    def witness(self, stream=None):
        # Bind to already-submitted calls, never future enqueues or other runs.
        rows=(self.ops if self.detail else self.pending.values()) if self.context else ()
        ops = tuple(r for r in rows if r['submitted'] and not r['completed']
                    and (stream is None or r['stream']==stream)) if self.context else ()
        def confirm(proof):
            for r in ops: self.prove(r,proof)
        return confirm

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
        else:
            stats=self.running['routed_expert_demand','logical','demand']
            stats.update(logical_expert_bytes=rec['logical_expert_bytes'],
                         unique_expert_bytes=rec['unique_expert_bytes'])
        return rec

    def resident_hit(self,start,n):
        if self.context is None: raise RuntimeError('resident head hit outside a step')
        if self.detail:
            self.routes.append(dict(kind='resident_hit',layer=-1,group='lm_head_resident_hit',
                direction='logical',domain='reuse',slot=None,slot_generation=None,ticket=None,
                head_start=start,resident_hit_bytes=n))
        else:
            self.running['lm_head_resident_hit','logical','reuse']['resident_hit_bytes']+=n

    def access(self, rec, eid, hit):
        k='hit' if hit else 'miss'
        rec[k+'_bytes']+=rec['expert_bytes']
        if self.detail:
            rec[k+'_expert_ids'].append(eid)
        else:
            self.running['routed_expert_demand','logical','demand'][k+'_bytes']+=rec['expert_bytes']

    def reload(self,rec):
        rec['expert_reloads']+=1
        if not self.detail: self.running['routed_expert_demand','logical','demand']['expert_reloads']+=1

    def finish(self, success):
        if self.context is None:
            raise RuntimeError('no active ledger step')
        # Model publication must not be undone or retried because recording failed.
        # The runner checks require_valid() after completing the scheduler lifecycle.
        try:
            self._finish(success)
        except Exception as e:
            self.evidence_error=self.evidence_error or f'{type(e).__name__}: {e}'
        finally:
            self.steps+=1
            self.failed_steps+=int(not success)
            self.context=None
            self.ops,self.routes,self.running,self.pending=[],[],{},{}

    def _finish(self,success):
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
        if not self.detail:
            for key,values in self.running.items():
                self.totals[key].update(values)
        values=groups.values() if self.detail else self.running.values()
        if success and any(v['unknown_bytes'] or v['unsubmitted_bytes'] or
                           v['unique_expert_bytes']!=v['hit_bytes']+v['miss_bytes'] for v in values):
            self.evidence_error=self.evidence_error or 'successful step has unresolved transfers or demand'
            ctx['status']='unreconciled'
        if self.detail:
            with self._json.open('a') as f:
                for r in (*self.ops,*self.routes):
                    f.write(json.dumps(dict(ctx,**r),separators=(',',':'))+'\n')
            with self._csv.open('a',newline='') as f:
                writer=csv.writer(f)
                for key,values in sorted(groups.items()):
                    # Preserve the B1 CSV column positions. For shared ticks
                    # the owner/position cells hold ordered JSON arrays. JSONL
                    # additionally records the per-owner query lengths.
                    prefix=[ctx[k] for k in ('run_id','mode','step','request_id','phase','position','tokens','status')]
                    if 'request_ids' in ctx:
                        prefix[3]=json.dumps(ctx['request_ids'])
                        prefix[5]=json.dumps(ctx['positions'])
                    writer.writerow((*prefix,*key,*(values[f] for f in SIZE_FIELDS)))
    def require_valid(self):
        if self.evidence_error or self.context is not None:
            raise RuntimeError('incomplete transfer evidence: '+str(self.evidence_error or 'active step'))

    def summary(self):
        return dict(schema='qwen4-transfer-v1', run_id=self.run_id,mode=self.mode,
            steps=self.steps,failed_steps=self.failed_steps,detailed=self.detail,
            evidence_error=self.evidence_error, complete_evidence=self.evidence_error is None and self.context is None,
            physical_pcie_bytes=None, scope='software tensor payloads, not physical PCIe traffic',
            groups=[dict(group=g,direction=d,domain=domain,**{f:v[f] for f in SIZE_FIELDS})
                    for (g,d,domain),v in sorted(self.totals.items())])
