"""Read-only CPU probes for the exact local model files admitted by preflight."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

from .practical_device import require


def _gather(checkpoint, ids, config):
    """Read the same BF16 rows through the production stager and independent file offsets."""
    import torch
    from safetensors import safe_open
    from layer_streaming.mixed_vocab import stage_embedding
    name = "model.embed_tokens.weight"
    shards = json.loads((checkpoint/"model.safetensors.index.json").read_bytes())["weight_map"]
    path = checkpoint/shards[name]
    require(path.resolve().parent == checkpoint.resolve(), "unbound embedding shard")
    width = config.hidden_size * 2
    with path.open("rb") as src:
        size, = struct.unpack("<Q", src.read(8))
        require(0 < size < 1 << 26, "invalid embedding header")
        item = json.loads(src.read(size))[name]
        start, stop = item["data_offsets"]
        require(item["dtype"] == "BF16" and item["shape"] == [config.vocab_size, config.hidden_size]
                and stop-start == config.vocab_size * width, "embedding shape mismatch")
        rows = bytearray()
        for token in ids:
            src.seek(8+size+start+token*width)
            rows.extend(src.read(width))
    expected = torch.frombuffer(rows,dtype=torch.bfloat16).view(len(ids),-1)
    with safe_open(path, framework="pt", device="cpu") as f:
        actual = stage_embedding(f.get_tensor(name), torch.tensor(ids), torch.empty_like(expected))
        require(torch.equal(actual.view(torch.int16),expected.view(torch.int16)), "embedding row mismatch")
    return dict(rows=ids, dtype=item["dtype"], shape=item["shape"], sha256=sha256(rows).hexdigest())


def _rope(config, ref):
    import torch
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    from layer_streaming.llama31 import Llama31DecodeExecutor
    from layer_streaming.qwen3 import Qwen3DecodeExecutor
    klass, oracle = {"llama": (Llama31DecodeExecutor, LlamaRotaryEmbedding),
                     "qwen3": (Qwen3DecodeExecutor, Qwen3RotaryEmbedding)}[ref.model_type]
    executor = klass.__new__(klass)
    executor.config = config
    cpu = torch.device("cpu")
    actual = executor._build_rotary_embedding(LlamaRotaryEmbedding, cpu)
    expected = oracle(config=ref,device=cpu)
    positions = [0,15,16,17,127,128,129,2048,8191,8192,ref.max_position_embeddings-1]
    x = torch.empty((1,len(positions),actual.inv_freq.numel()*2),dtype=torch.bfloat16)
    pos = torch.tensor([positions])
    require(actual.inv_freq.dtype == expected.inv_freq.dtype == torch.float32
            and torch.equal(actual.inv_freq, expected.inv_freq)
            and actual.original_inv_freq is actual.inv_freq, "host RoPE differs from family reference")
    a, b = actual(x,pos), expected(x,pos)
    require(len(a)==len(b)==2 and all(u.dtype==v.dtype==x.dtype and torch.equal(u,v)
            for u,v in zip(a,b)), "RoPE position, scaling or rounding drift")
    return dict(positions=positions, theta=ref.rope_theta, scaling=ref.rope_scaling,
                inv_freq_fp32=sha256(actual.inv_freq.numpy().tobytes()).hexdigest(),
                bf16=[sha256(t.view(torch.int16).numpy().tobytes()).hexdigest() for t in a])


def frontend(checkpoint):
    from transformers import AutoTokenizer, AutoConfig
    from layer_streaming.model_config import load_local_model_config
    from layer_streaming.entry_manifest import text_policy
    from layer_streaming.chat import collect_stop_token_ids
    from layer_streaming.service import StreamingBatchService
    def local(factory):
        return factory.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    checkpoint = Path(checkpoint)
    cfg, ref = load_local_model_config(checkpoint), local(AutoConfig)
    fields = ("model_type","num_hidden_layers","hidden_size","num_attention_heads","num_key_value_heads",
              "intermediate_size","rms_norm_eps","hidden_act","max_position_embeddings","vocab_size",
              "rope_theta","tie_word_embeddings")
    props = {key:getattr(ref,key) for key in fields}
    require(all(getattr(cfg,k)==v for k,v in props.items()) and cfg.hidden_act=="silu"
            and (getattr(cfg,"head_dim",None) or cfg.hidden_size//cfg.num_attention_heads)==
                (getattr(ref,"head_dim",None) or ref.hidden_size//ref.num_attention_heads),
            "normalized model changed numerical semantics")
    tok, direct = local(AutoTokenizer), local(AutoTokenizer)
    ids = collect_stop_token_ids(cfg,tok,checkpoint=checkpoint)
    generation = json.loads((checkpoint/"generation_config.json").read_bytes())["eos_token_id"]
    stop = set(generation if isinstance(generation,list) else [generation])
    stop.update([direct.eos_token_id])
    if ref.eos_token_id is not None:
        stop.update(ref.eos_token_id if isinstance(ref.eos_token_id,list) else [ref.eos_token_id])
    require(set(ids)==stop, "unexpected default stop token")
    policy = text_policy()
    svc = StreamingBatchService(SimpleNamespace(executor=SimpleNamespace(config=cfg)),tok,
                                default_eos_token_ids=ids,chat_template_date=policy["date_string"])
    text = "翻译成英文：你好，世界🌍。"
    messages = [dict(role="user",content=text)]
    rendered = direct.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                          date_string=policy["date_string"])
    prompt = direct.encode(text,add_special_tokens=True,truncation=False)
    chat = direct.encode(rendered,add_special_tokens=False,truncation=False)
    require(svc.encode_prompt(text)==prompt and svc.encode_messages(messages)==chat
            and chat == direct.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                    truncation=False), "template, date, BOS or token mismatch")
    return dict(scope="cpu_input_math_only",qualification=False, config=props, rope=_rope(cfg,ref),
                template=sha256(tok.chat_template.encode()).hexdigest(), tokenizer=type(tok).__name__,
                tokenizer_size=len(tok), bos=tok.bos_token_id, eos=sorted(ids), policy=policy,
                prompt=text,messages=messages,prompt_tokens=prompt,message_tokens=chat,
                embedding=_gather(checkpoint,[cfg.vocab_size-1,0,prompt[0],chat[-1],0],cfg))


def transport(checkpoint):
    """Exercise real service, scheduler, CLI collector, JSON and SSE with isolated synthetic logits."""
    import torch
    from unittest.mock import patch
    from http.client import HTTPConnection
    from threading import Thread, get_native_id
    from transformers import AutoTokenizer
    from layer_streaming import batch_scheduler, dense_fusion
    from layer_streaming.entry_manifest import execute_requests
    from layer_streaming.service import StreamingBatchService, BatchDemandPolicy, make_http_server
    from layer_streaming.model_config import load_local_model_config
    info = frontend(checkpoint)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    cfg = load_local_model_config(checkpoint)
    text = "中文输出，🌍你好！"
    output = tok.encode(text,add_special_tokens=False)
    expected_text = [tok.decode(output[:n+1],skip_special_tokens=True) for n in range(len(output))]
    require(expected_text[-1]==text and len(info["eos"])>1, "wrong multilingual fixture")
    routes = [dict(prompt=info["prompt"]),dict(messages=info["messages"]),
              dict(prompt_tokens=info["prompt_tokens"]),dict(prompt_tokens=info["message_tokens"])]
    class Pages:
        active_tier_enabled = False
        selection = SimpleNamespace(name="dense")
        page_size = 16
        page_pool = SimpleNamespace(page_count=256,page_size=16,free_pages=256,reserved_free_pages=0)
        def create_request(self,limit,request_id):
            return SimpleNamespace(request_id=request_id,sequence_length=0,block_table=SimpleNamespace(handles=[]))
        def quiesce(self): pass
        def release(self,state): released.append(state.request_id)
        def profile_stats(self):
            return dict(actual_attention_execution_summary=None,provider_routing_summary=None)
    released, workers = [],set()
    from layer_streaming.batch_schedule import BatchSchedule, BatchScheduleCapability, RAGGED_CHUNKS
    cap = BatchScheduleCapability(RAGGED_CHUNKS, range(1,5),128,512,512,2,16,
            phase_routes=(("prefill","synthetic"),("decode","synthetic")))
    with patch.object(batch_scheduler,"prepare_batch_schedule",
                      return_value=BatchSchedule(cap,8,4,4,128,512,512,4)):
        scheduler = batch_scheduler.ContinuousBatchScheduler(Pages(),
            SimpleNamespace(top_k=1,kv_cache=None,config=cfg),SimpleNamespace(device=torch.device("cpu")))
    def work(executor,runtime,request_ids,tokens,positions):
        workers.add(get_native_id())
        require(dense_fusion.selected()==("qkv",), "service execution thread lost fusion settings")
        result = {}
        for state,owner,submitted in zip(executor.kv_cache.states,request_ids,tokens,strict=True):
            item = scheduler.requests[owner]
            want = info["message_tokens" if owner%2==0 else "prompt_tokens"]
            require(tuple(want)==item.prompt,"different prompt at dispatch")
            state.sequence_length += len(submitted)
            n=len(item.generated)
            token = output[n] if n<len(output) else info["eos"][(owner-1)%len(info["eos"])]
            result[owner] = (torch.tensor([1.]),torch.tensor([token]))
        return result
    def body(i, stop):
        return dict(routes[(i-1)%4],request_id=i, sampling=dict(top_k=1,temperature=0,
                    max_new_tokens=len(output)+(2 if stop else 0)))
    with dense_fusion.fusion_scope(["qkv"]):
        svc = StreamingBatchService(scheduler,tok,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(30),
              chat_template_date=info["policy"]["date_string"],default_eos_token_ids=info["eos"])
    svc.entry_identity = {"scope":"synthetic_output"}
    ids = info["eos"]
    def check(r,i,stop):
        require(r["request_id"]==i and r["status"]=="finished" and r["text"]==text
                and r["token_ids"]==output+([ids[(i-1)%len(ids)]] if stop else [])
                and r["finish_reason"]==("eos" if stop else "length"), "terminal output mismatch")
    with patch.object(batch_scheduler,"run_batch_work_item",side_effect=work):
        try:
            first = execute_requests(svc,svc.entry_identity,[body(i,True) for i in range(1,5)])
            for i,r in enumerate(first["results"],1):
                check(r,i,True)
            with make_http_server(svc) as server:
                thread = Thread(target=server.serve_forever,kwargs=dict(poll_interval=.02),daemon=True)
                thread.start()
                try:
                    for i in range(5,9):
                        stream = i>6
                        client = HTTPConnection(*server.server_address, timeout=8)
                        try:
                            client.request("POST","/v1/generate",json.dumps(body(i,False)).encode(),
                                {"Accept":"text/event-stream" if stream else "application/json"})
                            resp = client.getresponse()
                            raw = resp.read()
                            require(resp.status==200,"transport error")
                        finally:
                            client.close()
                        if not stream:
                            check(json.loads(raw),i,False)
                            continue
                        frames = [json.loads(s[6:]) for s in raw.splitlines() if s.startswith(b"data: ")]
                        require([f["token_id"] for f in frames[:-1]]==output and
                                [f["text"] for f in frames[:-1]]==expected_text and
                                all(f["request_id"]==i for f in frames[:-1])
                                and frames[-1]==dict(status="finished",finish_reason="length",output_tokens=len(output)),"SSE text or token mismatch")
                finally:
                    server.shutdown()
                    thread.join(3)
            svc.submit_body(body(9,False),time.perf_counter())
            stream=svc.events(9)
            require(next(stream)[0]=="token","missing first delivery")
            stream.close()
            svc.release_stream(9)
            check(svc.collect(svc.submit_body(body(10,True),time.perf_counter()).request_id),10,True)
            require(bool(workers) and get_native_id() not in workers and sorted(released)==list(range(1,11))
                    and not svc.cleanup_errors and not scheduler.requests and not svc.streams, "worker or retired request leak")
        finally:
            svc.close()
    return dict(scope="real_frontend_synthetic_logits_cpu",qualification=False,token_ids=output,
                text=text,stops=ids,cli=4,http=2,sse=2,disconnect=1,after_cancel=1)


def main():
    import argparse
    import os
    from .practical_launch import save
    from .practical_resume import MODELS
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--suite",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("NVIDIA_VISIBLE_DEVICES")=="void"
            and not args.out.exists(),"fresh masked CPU probe required")
    results={}
    for model in MODELS:
        file=args.suite/model/"dynamic"/"entry.json"
        entry=json.loads(file.read_bytes())
        results[model]=dict(entry_sha256=sha256(file.read_bytes()).hexdigest(),
                            checkpoint_sha256=entry["checkpoint_sha256"],**transport(entry["checkpoint"]))
    save(args.out,results)


if __name__=="__main__":
    main()
