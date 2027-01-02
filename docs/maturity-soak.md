# D1 Dense lifecycle controller

`tools.soak_dense_release` runs the actual local service, with HTTP clients in
a separate process. The Native profiles are graded separately. This command
tests resource lifetime and request isolation. The fixed output lengths use
an explicit empty EOS list. Natural stopping and independent model quality
have separate tests.

## Run

Use a clean, frozen checkout and write logs outside it. Choose a new output
file. Run the CUDA command inside an authorized, monitored single-device
launcher session with enough time for loading, warmup, at least eight measured
hours and shutdown. The practical SDPA profile checks the live device binding,
driver-visible UUID and PCI address before service startup, checks the active
session during execution, and compares the UUID and SM with the actual CUDA
runtime and whole-card measurements. A missing grant or heartbeat fails the
run.

```sh
python -B -m tools.soak_dense_release --manifest "$MANIFEST" \
  --workload "$WORKLOAD" --output "$LOGDIR/d1.jsonl" --allow-cuda --timeout 300
```

The timeout applies to individual operations and drains. It does not shorten
the measurement window. Use the same command without `--allow-cuda` and with
a CPU manifest to exercise the HTTP lifecycle locally. CPU results always
have scope `CPU_LIFECYCLE_ONLY`.

Use a `cascade.d3.workload.v1` workload with at least two distinct lengths,
a unique first prompt for cancellation, at least three output tokens per
request, and a request crossing a KV page. Keep enough active slots for
the complete wave. As one example, the following workload fits the generated
tiny CPU fixture with 16-token pages.

```json
{
  "schema": "cascade.d3.workload.v1",
  "requests": [
    {"id": "cancel", "input_ids": [2,3,4], "max_new_tokens": 16},
    {"id": "cross", "input_ids": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22], "max_new_tokens": 8}
  ]
}
```

## Evidence

The controller verifies BF16 safetensors against the tensors loaded in the
host weight store, including shape, logical role, content, declared aliases
and mapped checkpoint names. It binds the live runtime, writer, phase plan,
device, rank budgets, source revision and tool hashes. The final check hashes
the loaded tensors again. Unsupported layouts fail closed.

Every work item is checked against ordered request IDs, absolute positions,
query lengths and visible lengths. Before the wave is accepted, the consumed
tokens must match the prompt and the previously delivered output tokens.
Each layer must have the expected dispatcher and returned provider, a matching
backend invocation, real operator inputs, and a distinct completed CUDA event.
The controller reconciles counts with both the dispatcher and KV metrics.

| Profile and phase | Submitted operation | Physical width | Calls per layer at logical width N |
| --- | --- | --- | --- |
| Practical SDPA Prefill and Decode | Gather and PyTorch SDPA | 1 | N |
| Varlen Prefill | Gather and PyTorch SDPA, legacy empty binding tail | 1 | N |
| Varlen Decode | `aten::_flash_attention_forward` | N | 1 |

The JSONL `aten_sample` records independently profile the first item of
each phase and logical width during warmup and after each measured drain.
These records retain layer, owner, query/key/value shapes, SDPA parent
and leaf evidence or packed offsets. Other items have live submission,
operand, route and completion checks without continuous profiling. The
controller releases event references after a wave, a sample or a work item
that brings the retained count to 1,024. Each drain reports cumulative
operator counts and profiled item counts under `route_evidence`. Measured
request totals exclude the isolated serial references and warmup.

GPU acceptance requires at least 1,000 finished requests, eight elapsed
hours after warmup, at least nine drains with gaps no larger than 3,660
seconds, and the existing memory, cleanup and output checks. The driver
starts looking for a drain after 55 minutes to allow for wave duration.
It exercises cancellation, live replacement sharing a work item with a
survivor, mixed lengths and cross-page use. A failed or interrupted run
retains flushed evidence and cannot resume as a passing session. Only the
live controller can issue `GPU_SOAK_PASS`. The result covers that lifecycle
run only.

## Regression checks

```sh
CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 python -B -m unittest -v \
  tests.test_maturity_soak tests.test_dense_resource_accounting

# Separate loopback test
CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 python -B -m unittest -v \
  tests.test_dense_resource_soak_http
```

The independent test receipts exercise shape, provider, weight and drain
validators. They cannot confer CUDA qualification.
