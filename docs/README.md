# Documentation

## Entry points and evidence

| Purpose | Entry | Status |
| --- | --- | --- |
| Current capabilities | [Status](STATUS.md) | Current verified scope and qualification state. |
| Continuous batching | [Experimental profiles](CONTINUOUS_BATCHING.md) | Unified scheduler, bounded opt-in profiles. |
| Numerical gates | [Numerical accuracy](NUMERICAL_ACCURACY.md) | Frozen comparisons and known limitations. |
| Public CLI | `cascade` (`run`, `chat`, `validate`, `benchmark`, `serve`) | Dispatches to maintained tools in `tools/`; see `cascade --help`. `serve` is experimental. |
| Internal validation | `tools/validate_kv_stack.py`, `tools/accept_checkpoint.py` | Development and qualification helpers; run with local fixtures first. |
| KV cache regression | [Retirement coverage](KV_RETIREMENT_MAP.md) | Maps former ablation tests to maintained paged KV contracts and identifies retired semantics. |
| Historical results | Date-stamped reports in `docs/` and the [external history index](HISTORY_ARCHIVE_INDEX.md) | Evidence for their recorded code, model, and device versions; not current qualification. |

`tools/benchmark.py` and `tools/soak_tiny.py` use the paged KV runtime. The
obsolete ablation cache is no longer shipped. The repository license, third-party provenance, and public
release policy remain maintainer decisions in the [release checklist](OPEN_SOURCE_READINESS.md).

`cascade run`, `validate`, `chat`, and `benchmark` accept `--config` with a JSON
object of CLI destination names, for example `{"weight_store":"pinned_staging",
"slots":2,"prefetch_depth":0}`. Explicit CLI values override the file; missing
values keep each command's legacy default. `--host-store` aliases
`--weight-store`. See [workstation closure](WORKSTATION_CLOSURE.md) for the
current streaming call chain, four minimal configurations and capability gate.

## Start here

- [Architecture](ARCHITECTURE.md) describes runtime ownership and execution
  boundaries.
- [Status](STATUS.md) separates implemented functionality from real-model and
  performance qualification.
- [Workstation closure](WORKSTATION_CLOSURE.md) traces public options to runtime
  ownership and lists pending device checks.
- [Validation queue](VALIDATION_QUEUE.md) carries real model, GPU and NCCL
  commands and pass conditions.
- [Development guide](DEVELOPMENT_GUIDE.md) describes the local development
  workflow.
- [Docker guide](DOCKER_GUIDE.md) describes containerized setup.
- [Open-source readiness](OPEN_SOURCE_READINESS.md) tracks publication gates.

## Technical contracts

- [API stability](API_STABILITY.md)
- [KV architecture contract](KV_ARCHITECTURE_CONTRACT.md)
- [KV numerical contract](KV_NUMERICAL_CONTRACT_V2.md)
- [Quantization format](QUANTIZATION_FORMAT.md)
- [Hardware compatibility](NVIDIA_HARDWARE_COMPATIBILITY.md)
- [Provider build guide](PROVIDER_BUILD_GUIDE.md)

## Historical material

Date-stamped validation and implementation reports are retained as historical
evidence only. They do not override the current architecture, status, API, or
numerical-contract documents.

## Architecture and historical handoff

- [Final architecture](ARCHITECTURE_FINAL.md)
- [Source reconciliation](SOURCE_MERGE_REPORT.md)
- [CPU results](TEST_STATUS_REPORT.md)
- [Cleanup and recovery](PROJECT_CLEANUP_REPORT.md)
- [Historical evidence and retired entry points](HISTORY_ARCHIVE_INDEX.md)
- [Canonical deployment](../deployment/docker/README.md)
