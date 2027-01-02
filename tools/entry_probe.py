"""Installed wheel probe. Only starts ephemeral loopback services owned by this process."""
import argparse,json,os,re,signal,subprocess,sys,time
from pathlib import Path
from urllib.request import ProxyHandler,Request,build_opener

def require(ok,why):
    if not ok: raise RuntimeError(why)

def read(p): return json.loads(p.read_bytes())
def save(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False)

def expected_tokens(case,req,free):
    """Repeated prompts are valid. Preserve the frozen owner order."""
    result=[]
    for spec,body in zip(case["requests"],req,strict=True):
        count=body["sampling"]["max_new_tokens"]
        tokens=free[spec["id"]]["tokens"]
        require(spec["prompt_ids"]==body["prompt_tokens"] and count==len(spec["forced_ids"])+1==len(tokens),
                "wrong installed prompt or generation length")
        result.append(tokens)
    return result


def _ids(values, vocab):
    return isinstance(values, list) and all(type(t) is int and t >= 0 and (vocab is None or t < vocab)
                                            for t in values)


def _check_delivery(body, tokens, reason, stops, vocab):
    """The first emitted EOS ends the request, even at the length limit."""
    from layer_streaming.chat import SamplingConfig
    limit = body.get("sampling", {}).get("max_new_tokens", SamplingConfig.max_new_tokens)
    require(type(limit) is int and _ids(tokens, vocab) and 0 < len(tokens) <= limit,
            "invalid natural delivery length or token")
    require(not set(tokens[:-1]).intersection(stops), "delivery continued after EOS")
    if tokens[-1] in stops:
        require(reason == "eos", "missing EOS finish reason")
    else:
        require(reason == "length" and len(tokens) == limit, "invalid natural stop or early truncation")


def natural_rows(document, manifest, requests, default_eos, vocab):
    """Bind independent HF deliveries to the exact checkpoint and ordered requests."""
    def encoded(data):
        return json.dumps(data, sort_keys=True, allow_nan=False)
    require(document.get("schema") == "cascade.natural.v1"
            and document.get("checkpoint_sha256") == manifest["checkpoint_sha256"]
            and encoded(document.get("requests")) == encoded(requests)
            and isinstance(requests, list) and requests
            and isinstance(document.get("rows"), list) and len(document["rows"]) == len(requests),
            "natural reference does not match checkpoint or ordered requests")
    for body, row in zip(requests, document["rows"], strict=True):
        stops = body.get("eos_token_ids", list(default_eos))
        require(_ids(stops, vocab) and _ids(row.get("eos_token_ids"), vocab)
                and set(row["eos_token_ids"]) == set(stops), "natural reference stop set mismatch")
        _check_delivery(body, row["token_ids"], row["finish_reason"], stops, vocab)
    return document["rows"]


def compare_deliveries(requests, cli_rows, http, expected, *, natural=None, vocab=None):
    tokens = [r["token_ids"] for r in cli_rows]
    reasons = [r["finish_reason"] for r in cli_rows]
    require(len(tokens) == len(requests) and all(r["status"] == "finished" for r in cli_rows)
            and tokens == http["rows"] and reasons == http["finish_reasons"]
            and all(_ids(row, vocab) for row in tokens + http["rows"])
            and all(r in ("eos", "length") for r in reasons), "CLI / HTTP token or finish reason mismatch")
    for body, row in zip(requests, cli_rows, strict=True):
        if "request_id" in body:
            require(body["request_id"] == row.get("request_id"), "CLI request order changed")
    if natural is None:
        require([len(row) for row in tokens] == [r["sampling"]["max_new_tokens"] for r in requests],
                "fixed-step delivery length mismatch")
        for body, ids, reason in zip(requests, tokens, reasons, strict=True):
            if "eos_token_ids" in body:
                _check_delivery(body, ids, reason, body["eos_token_ids"], vocab)
        reason_match = None
    else:
        for body, ids, reason, reference in zip(requests, tokens, reasons, natural, strict=True):
            _check_delivery(body, ids, reason, reference["eos_token_ids"], vocab)
        reason_match = reasons == [r["finish_reason"] for r in natural]
    token_match = tokens == expected if expected is not None else None
    match = token_match if reason_match is None else token_match and reason_match
    return dict(cli_http_equal=True, hf_equal=match,
                hf_tokens_equal=token_match, hf_reasons_equal=reason_match, natural=natural is not None)


def verify_installed_monitor(root, binding):
    """Bind both CLI and HTTP to their own observed NVML compute processes."""
    from tools.practical_bench import check_binding
    minimum = check_binding(binding, binding["uuid"])
    cases = read(root/"actors.json")
    roles = ("binding", "cli", "http")
    require(set(cases) == set(roles), "incomplete process log")
    previous = binding.get("issued_at", 0)
    expires = binding["authorization"].get("expires_at")
    pids = set()
    for role in roles:
        row = cases[role]
        require(type(row["pid"]) is int and row["pid"] > 0 and row["pid"] not in pids
                and previous <= row["start"] < row["end"] and (expires is None or row["end"] < expires),
                "reused or out-of-window service actor")
        previous = row["end"]
        pids.add(row["pid"])
    seen, totals = set(), set()
    times = {r:[] for r in roles}
    previous = None
    with (root/"monitor.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            sample = json.loads(line)
            device,minor,free,total,util = sample["gpu"]
            totals.add(int(total))
            when = sample["time"]
            require(device == binding["uuid"] and minor == binding["minor"]
                    and minimum <= int(free) <= int(total) and 0 <= int(util) <= 100
                    and (previous is None or previous < when), "device, pressure or clock changed")
            previous = when
            for key,actor in cases.items():
                if actor["start"] <= when <= actor["end"]:
                    times[key].append(when)
            for uid,pid,_ in sample["processes"]:
                role = next((key for key, actor in cases.items() if str(actor["pid"]) == pid
                             and actor["start"] <= when <= actor["end"]), None)
                require(uid == device and role is not None, "foreign device or process in installed test")
                seen.add(role)
    require(len(totals) == 1 and {"cli","http"} <= seen and previous >= cases["http"]["end"],
            "missing installed CLI or HTTP card samples")
    from tools.practical_monitor import check_window
    for key in ("cli","http"):
        try:
            check_window(cases[key]["start"],cases[key]["end"],times[key])
        except ValueError as exc:
            raise RuntimeError("incomplete installed monitoring for "+key) from exc
    return totals.pop() << 20


def stop_owned(proc,client):
    """Reap a private process group even if the loopback client hangs."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        if client is not None and client.poll() is None:
            client.terminate()
            try:
                client.wait(timeout=2)
            except subprocess.TimeoutExpired:
                client.kill()
                client.wait(timeout=1)
    finally:
        if proc.poll() is None:
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def main():
    q=argparse.ArgumentParser()
    for k in ('manifest','requests','out','wheel'):q.add_argument('--'+k,required=True,type=Path)
    reference=q.add_mutually_exclusive_group()
    reference.add_argument('--cpu-expected',type=Path)
    reference.add_argument('--natural-expected',type=Path)
    q.add_argument('--uuid')
    reference.add_argument('--hf',type=Path)
    a=q.parse_args()
    import layer_streaming,tools
    from tools.practical_campaign import inspect_card,digest
    from tools.practical_device import active,uuid_ok
    prefix=Path(sys.prefix)
    site=Path(layer_streaming.__file__).parent.parent
    require(site.is_relative_to(prefix) and Path(tools.__file__).parent.parent==site,'foreign installation')
    from tools.qualify_release_d2 import wheel_pin
    payload = wheel_pin(a.wheel)
    m=read(a.manifest)
    req=read(a.requests)
    cpu=a.cpu_expected is not None or (a.natural_expected is not None and not a.uuid)
    env=os.environ.copy()
    profile=m['profile']
    expected=None
    natural=None
    vocab=None
    binding=None
    if cpu:
        require(profile=='cpu_dense_reference' and not a.uuid and not a.hf and
                env.get('CUDA_VISIBLE_DEVICES')=='-1','CPU fixture only')
        if a.cpu_expected:
            expected=read(a.cpu_expected)
    else:
        binding=active(env)
        require(binding["uuid"]==a.uuid,"allocation and requested UUID differ")
        require(profile=='native_practical_sdpa' and m['native']['sm']==binding['sm'] and
                uuid_ok(a.uuid),'authorized practical only')
        if a.hf:
            from tools.qualify_release_d2 import load_arm
            r,hf=load_arm(a.hf)
            ident=r['identity']
            require(r['arm']=='hf' and ident['entry_manifest_sha256']==digest(a.manifest) and
                    ident['device']['gpu_uuid']==a.uuid[4:].lower().replace('-',''),'wrong HF source')
            expected=expected_tokens(ident["case"],req,hf["free"])
        elif not a.natural_expected:
            need=m["limits"]["host_budget_mib"]
            require(binding["authorization"].get("host_memory_mib",0)>=need>0 and len(req)==1,
                    'explicit host memory approval required for oversize probe')
            avail=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])
            require(avail>need*1024*1.25,'insufficient host headroom for over-VRAM smoke')
    if a.natural_expected:
        from transformers import AutoTokenizer
        from layer_streaming.model_config import load_local_model_config
        from layer_streaming.chat import collect_stop_token_ids
        checkpoint=(a.manifest.resolve().parent/m["checkpoint"]).resolve(strict=True)
        config=load_local_model_config(checkpoint)
        tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        default_eos=collect_stop_token_ids(config,tokenizer,checkpoint=checkpoint)
        vocab=config.vocab_size
        natural=natural_rows(read(a.natural_expected),m,req,default_eos,vocab)
        expected=[row["token_ids"] for row in natural]
    out=a.out
    out.mkdir(exist_ok=False,parents=True)
    save(out/'run.json',dict(uuid=a.uuid,allocation=binding,wheel=payload['sha256'],
         checked_python_files=payload['checked_python_files'],
         checkpoint=str((a.manifest.resolve().parent/m["checkpoint"]).resolve(strict=True)),
         scope='CPU_ONLY' if cpu else 'SHARED_ENTRY_SMOKE_ONLY',manifest=m,requests=req,expected=expected,
         natural_expected=natural))
    cli=prefix/'bin/cascade'
    def stop(*a): raise InterruptedError('scheduler stop')
    # A nohup shell may leave SIGINT ignored across exec, including the CLI child.
    signal.signal(signal.SIGINT,signal.default_int_handler)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    actors={}
    with (out/'monitor.jsonl').open('x') as log:
        check_at=0.
        def inspect(group=None):
            nonlocal check_at
            if not cpu:
                if time.monotonic()>=check_at:
                    require(active(env)==binding,"assignment changed")
                    check_at=time.monotonic()+1
                inspect_card(a.uuid,binding["minor"],log,group,budget=binding["limits"])
        def run(name,cmd,server=False):
            if not cpu:
                for _ in range(3):
                    inspect()
                    time.sleep(2)
            path=out/(name+'.log')
            with path.open('xb') as f:
                proc=subprocess.Popen(cmd,env=env,start_new_session=True,stdout=f,stderr=f)
                actors[name] = dict(pid=proc.pid, start=time.time())
                client=None
                try:
                    deadline=time.monotonic()+2400
                    while proc.poll() is None:
                        require(time.monotonic()<deadline,'probe timeout')
                        inspect(proc.pid)
                        if server:
                            if client is None:
                                match=re.search(r'SSE listening on 127\.0\.0\.1:(\d+)',path.read_text())
                                if match:
                                    client=subprocess.Popen([sys.executable,'-I','-B',__file__,'client',
                                            match[1],str(out)],env=dict(env,CUDA_VISIBLE_DEVICES='-1',
                                            NVIDIA_VISIBLE_DEVICES='void'),stdout=f,stderr=f)
                            elif client.poll() is not None:
                                require(client.returncode==0,'HTTP client failure')
                                os.killpg(proc.pid,signal.SIGINT)
                                shutdown=time.monotonic()+30
                                while proc.poll() is None:
                                    require(time.monotonic()<shutdown,'shutdown timeout')
                                    inspect(proc.pid)
                                    time.sleep(.5)
                                require(proc.returncode in (0,-signal.SIGINT,130),'shutdown error')
                                return
                        time.sleep(.5)
                    require(not server and proc.returncode==0,name+' failed')
                finally:
                    stop_owned(proc,client)
                    actors[name]["end"] = time.time()
        if not cpu:
            run('binding',[sys.executable,'-I','-B','-c','from tools.practical_device import smoke; smoke()'])
            time.sleep(2)
        options=['--execution-manifest',str(a.manifest)]
        run('cli',[str(cli),'run',*options,'--requests',str(a.requests),'--output',str(out/'cli.json')])
        cli_result=read(out/'cli.json')
        att=cli_result['observation']['actual_attention']
        require(att['total_calls']>0 and not any(att[k] for k in
            ('fallback_calls','pending_calls','failed_calls','unresolved_error_calls')),'attention failure')
        if not cpu: time.sleep(2)
        run('http',[str(cli),'serve',*options,'--port','0'],True)
        if not cpu:time.sleep(2);inspect()
    save(out/"actors.json",actors)
    if not cpu:
        require(active(env)==binding,"assignment lost")
        verify_installed_monitor(out,binding)
    result=read(out/'http.json')
    verify_streams(out,req,result)
    ident=cli_result['identity']
    require(ident==result['identity'] and ident['profile']==profile and
            ident['checkpoint_sha256']==m['checkpoint_sha256'] and not ident['production_admitted'],'identity')
    if not cpu:
        require(ident['phase_providers']==dict(prefill='gather_sdpa_prefill',decode=profile)
            and ident['device']=='cuda:0' and ident['dtype']=='torch.bfloat16','operator mismatch')
    comparison=compare_deliveries(req,cli_result["results"],result,expected,natural=natural,vocab=vocab)
    save(out/'comparison.json',dict(**comparison,
         scope='CPU_ONLY' if cpu else 'SHARED_ENTRY_SMOKE_ONLY',qualification=False))
    if cpu: require(comparison["hf_equal"],'CPU reference drift')

def parse_delivery(wire, owner):
    from io import BytesIO
    from tools.replay_validation_service import checked_events
    tokens = []
    reason = None
    for event, data in checked_events(BytesIO(wire), owner):
        if event == "token":
            tokens.append(data["token_id"])
        else:
            require(event == "done" and data.get("status") == "finished", "incomplete HTTP delivery")
            reason = data["finish_reason"]
    return tokens, reason


def verify_streams(folder, requests, http):
    """Recompute deliveries from the ordered service wires, including automatically assigned IDs."""
    from hashlib import sha256
    require(len(http["rows"]) == len(http["finish_reasons"]) == len(requests) > 0,
            "missing HTTP responses")
    previous = 0
    evidence = {}
    for i,body in enumerate(requests):
        owner = body.get("request_id", previous + 1)
        require(type(owner) is int and 0 <= owner < 2**63-1 and (not i or owner > previous),
                "invalid or non-increasing HTTP owner")
        path = folder / f"stream-{i}.sse"
        wire = path.read_bytes()
        tokens, reason = parse_delivery(wire, owner)
        require(tokens == http["rows"][i] and _ids(http["rows"][i], None)
                and reason == http["finish_reasons"][i], "stream and HTTP receipt disagree")
        evidence[path.name] = sha256(wire).hexdigest()
        previous = owner
    require(evidence == http["streams"], "changed stream bytes")
    return evidence


def client(port,out):
    from hashlib import sha256
    number = int(port)
    require(0 < number <= 65535 and str(number) == str(port), "invalid localhost port")
    url='http://127.0.0.1:'+str(number)
    http=build_opener(ProxyHandler({}))
    with http.open(url+'/healthz',timeout=10) as rsp: ident=json.load(rsp)['identity']
    rows=[]
    reasons=[]
    streams={}
    previous=0
    for i,body in enumerate(read(out/'run.json')['requests']):
        req=Request(url+'/v1/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with http.open(req,timeout=600) as rsp: wire=rsp.read()
        path=out/f"stream-{i}.sse"
        with path.open("xb") as f:
            f.write(wire)
        streams[path.name]=sha256(wire).hexdigest()
        owner=body.get("request_id",previous+1)
        tokens,reason=parse_delivery(wire,owner)
        reasons.append(reason)
        rows.append(tokens)
        previous=owner
    save(out/'http.json',dict(identity=ident,rows=rows,finish_reasons=reasons,streams=streams))

if __name__=='__main__':
    if sys.argv[1:2]==['client']:client(str(int(sys.argv[2])),Path(sys.argv[3]))
    else:main()
