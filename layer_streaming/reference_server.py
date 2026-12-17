"""Bounded loopback HTTP service backed by the native Transformers model."""

import argparse
import json
import logging
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import time
from uuid import uuid4

import psutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .adapter import ExecutionPolicy, adapter_for_config

MAX_BODY_BYTES = 65536
MEMORY_RESERVE_BYTES = 2 * 1024**3
RETRY = {"error": {"message": "service is busy", "type": "server_error"}}


class RequestError(ValueError):
    pass


class ReferenceEngine:
    def __init__(self, checkpoint, device, context_limit, output_limit, model_id):
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        if config.model_type != "llama":
            raise ValueError("reference service currently supports Llama checkpoints")
        adapter = adapter_for_config(config)
        policy = ExecutionPolicy.from_config(config)
        if policy.quantization is not None:
            raise ValueError("reference service requires unquantized weights")
        plan = adapter.build_execution_plan(config, policy)
        adapter.validate_checkpoint(checkpoint, config, policy).raise_for_error()
        if not 1 <= output_limit < context_limit <= config.max_position_embeddings:
            raise ValueError("invalid context and output token limits")
        self.context_limit = context_limit
        self.output_limit = output_limit
        self.model_id = model_id
        self.device = torch.device(device)
        self.lock = Lock()
        weight_bytes = sum(path.stat().st_size for path in checkpoint.glob("*.safetensors"))
        geometry = plan.geometry
        kv_bytes = (4 * geometry.num_hidden_layers * geometry.num_key_value_heads
                    * geometry.head_dim * context_limit)
        required = weight_bytes + kv_bytes + MEMORY_RESERVE_BYTES
        if not weight_bytes or required > psutil.virtual_memory().available:
            raise ValueError("insufficient available RAM for the checkpoint and inference budget")
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            if required > free:
                raise ValueError("insufficient free GPU memory for resident weights and KV budget")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16,
        ).to(self.device).eval()

    def complete(self, body, chat):
        prompt_key = "messages" if chat else "prompt"
        if not isinstance(body, dict):
            raise RequestError("request must be a JSON object")
        unknown = body.keys() - {prompt_key, "model", "max_tokens", "temperature", "stream"}
        if unknown:
            raise RequestError("unsupported request fields")
        if body.get("model", self.model_id) != self.model_id:
            raise RequestError("unknown model")
        if body.get("stream", False) is not False or type(body.get("temperature", 0)) not in (int, float) or body.get("temperature", 0) != 0:
            raise RequestError("only non-streaming greedy generation is supported")
        limit = body.get("max_tokens", min(16, self.output_limit))
        if type(limit) is not int or not 1 <= limit <= self.output_limit:
            raise RequestError("max_tokens must be an integer within the server limit")
        value = body.get(prompt_key)
        if chat:
            if not isinstance(value, list) or not value or len(value) > 32:
                raise RequestError("messages must contain 1 to 32 turns")
            if any(not isinstance(m, dict) or set(m) != {"role", "content"}
                   or m["role"] not in ("system", "user", "assistant")
                   or not isinstance(m["content"], str) for m in value):
                raise RequestError("messages must contain supported roles and text")
            if not self.tokenizer.chat_template:
                raise RequestError("checkpoint lacks a chat template")
            try:
                value = self.tokenizer.apply_chat_template(
                    value, tokenize=False, add_generation_prompt=True,
                )
            except (ValueError, TypeError) as error:
                raise RequestError("messages do not conform to the chat template") from error
        elif not isinstance(value, str) or not value.strip():
            raise RequestError("prompt must be non-empty text")

        with self.lock, torch.inference_mode():
            encoded = self.tokenizer(value, return_tensors="pt", add_special_tokens=not chat,
                                     return_token_type_ids=False)
            input_count = encoded.input_ids.shape[-1]
            if input_count < 1 or input_count + limit > self.context_limit:
                raise RequestError("request exceeds the context token limit")
            token_ids = self.model.generate(
                **encoded.to(self.device), max_new_tokens=limit, do_sample=False,
                top_p=None, temperature=None, pad_token_id=self.tokenizer.eos_token_id,
            )[0, input_count:].tolist()
            completion = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        finish = "stop" if token_ids and token_ids[-1] in eos else "length"
        object_type = "chat.completion" if chat else "text_completion"
        choice = {"index": 0, "finish_reason": finish}
        if chat:
            choice["message"] = {"role": "assistant", "content": completion}
        else:
            choice["text"] = completion
        return {
            "id": "cmpl-" + uuid4().hex, "object": object_type,
            "created": int(time()), "model": self.model_id, "choices": [choice],
            "usage": {"prompt_tokens": input_count,
                      "completion_tokens": len(token_ids),
                      "total_tokens": input_count + len(token_ids)},
        }


def make_server(engine, port=0, slots=4):
    """Reserve one of a fixed number of connection slots before starting a thread."""
    if not 1 <= slots <= 32:
        raise ValueError("slots must be 1..32")
    available = BoundedSemaphore(slots)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def log_message(self, fmt, *args):
            pass

        def send_json(self, status, value):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def error_json(self, status, message, kind="invalid_request_error"):
            self.send_json(status, {"error": {"message": message, "type": kind}})

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ready", "engine": "hf-reference"})
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [
                    {"id": engine.model_id, "object": "model", "owned_by": "local"},
                ]})
            else:
                self.error_json(404, "route not found")

        def do_POST(self):
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                self.error_json(404, "route not found")
                return
            if self.headers.get("Transfer-Encoding"):
                self.error_json(400, "transfer encoding is unsupported")
                return
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1:
                    raise ValueError
                length = int(lengths[0])
                if not 1 <= length <= MAX_BODY_BYTES:
                    self.error_json(413, "request body exceeds the size limit")
                    return
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError
                body = json.loads(data)
            except (ValueError, socket.timeout, RecursionError):
                self.error_json(400, "invalid or incomplete JSON request")
                return
            try:
                result = engine.complete(body, self.path == "/v1/chat/completions")
            except RequestError as error:
                self.error_json(400, str(error))
                return
            except Exception:
                logging.getLogger(__name__).exception("reference inference failed")
                self.error_json(500, "inference failed", "server_error")
                return
            self.send_json(200, result)

    class Server(ThreadingHTTPServer):
        daemon_threads = False
        request_queue_size = 32

        def process_request(self, request, client_address):
            if not available.acquire(blocking=False):
                try:
                    request.settimeout(0.25)
                    payload = json.dumps(RETRY).encode()
                    headers = ("HTTP/1.0 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                               "Content-Length: %d\r\nConnection: close\r\n\r\n" % len(payload))
                    request.sendall(headers.encode("ascii") + payload)
                except OSError:
                    pass
                finally:
                    self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                available.release()
                raise

        def process_request_thread(self, request, client_address):
            try:
                super().process_request_thread(request, client_address)
            finally:
                available.release()

    return Server(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("hf-reference",), required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--model-id", default="cascade-local")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--connection-slots", type=int, default=4)
    args = parser.parse_args()
    engine = ReferenceEngine(args.checkpoint, args.device, args.max_context,
                             args.max_new_tokens, args.model_id)
    with make_server(engine, args.port, args.connection_slots) as server:
        print("HF reference service listening on http://127.0.0.1:%d" % server.server_port, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
