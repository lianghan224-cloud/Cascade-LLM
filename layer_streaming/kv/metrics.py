"""KV V1 runtime metrics with stable report semantics."""

from dataclasses import dataclass, fields, field


@dataclass
class KVMetrics:
    """Aggregate metrics; standalone callers serialize concurrent updates."""
    # ``False`` is deliberate: zero-valued tier counters are schema
    # initialization, not evidence that a tiered run was sampled.  The real
    # migration runtime must set this once it starts publishing observations.
    tier_metrics_sampled: bool = False
    pool_peak_pages: int = 0
    shared_pages: int = 0
    cow_count: int = 0
    fork_count: int = 0
    committed_tokens: int = 0
    append_tokens: int = 0
    append_calls: int = 0
    attention_calls: int = 0
    last_attention_execution: dict = None
    attention_execution_counts: list = field(default_factory=list)
    release_count: int = 0
    prefix_hits: int = 0
    prefix_misses: int = 0
    prefix_entries: int = 0
    prefix_pages: int = 0
    prefix_bytes: int = 0
    prefix_evictions: int = 0
    prefix_replacements: int = 0
    prefill_attention_ms: float = 0.0
    decode_attention_ms: float = 0.0
    workspace_peak_bytes: int = 0
    gpu_kv_capacity_bytes: int = 0
    gpu_kv_used_bytes: int = 0
    gpu_kv_free_bytes: int = 0
    gpu_kv_peak_used_bytes: int = 0
    gpu_kv_peak_used_pages: int = 0
    gpu_kv_capacity_pages: int = 0
    gpu_kv_used_pages: int = 0
    gpu_kv_free_pages: int = 0
    gpu_kv_high_watermark_bytes: int = 0
    gpu_kv_low_watermark_bytes: int = 0
    gpu_kv_high_watermark_pages: int = 0
    gpu_kv_low_watermark_pages: int = 0
    gpu_kv_above_high_watermark: bool = False
    gpu_kv_below_low_watermark: bool = False
    cpu_kv_capacity_bytes: int = 0
    cpu_kv_used_bytes: int = 0
    cpu_kv_reserved_bytes: int = 0
    cpu_kv_free_bytes: int = 0
    cpu_kv_peak_used_bytes: int = 0
    cpu_kv_capacity_pages: int = 0
    cpu_kv_used_pages: int = 0
    cpu_kv_reserved_pages: int = 0
    cpu_kv_free_pages: int = 0
    cpu_kv_high_watermark_bytes: int = 0
    cpu_kv_low_watermark_bytes: int = 0
    cpu_kv_above_high_watermark: bool = False
    cpu_kv_below_low_watermark: bool = False
    gpu_hits: int = 0
    cpu_hits: int = 0
    prefetch_count: int = 0
    prefetch_pages: int = 0
    prefetch_bytes: int = 0
    prefetch_wait_ms: float = 0.0
    prefetch_timeouts: int = 0
    eviction_count: int = 0
    eviction_pages: int = 0
    eviction_bytes: int = 0
    h2d_kv_bytes: int = 0
    d2h_kv_bytes: int = 0
    migration_failures: int = 0
    migration_cancellations: int = 0
    authority_changes: int = 0
    tier_version_mismatches: int = 0
    thrashing_count: int = 0
    thrash_window_operations: int = 0
    rgkv_pages_total: int = 0
    rgkv_pages_selected: int = 0
    rgkv_selection_calls: int = 0
    rgkv_index_bytes: int = 0
    rgkv_update_ms: float = 0.0
    rgkv_selection_enqueue_ms: float = 0.0
    rgkv_score_ms: float = 0.0
    rgkv_topk_ms: float = 0.0
    rgkv_timing_sampled: bool = False
    rgkv_cpu_sync_count: int = 0
    rgkv_host_authority_page_checks: int = 0
    rgkv_stale_index_count: int = 0
    # Dynamic execution-path audit counters.  These are incremented at known
    # Host boundaries; collecting them never reads a CUDA tensor or scalar.
    selected_metadata_d2h: int = 0
    selected_metadata_d2h_bytes: int = 0
    host_scalar_readbacks: int = 0
    explicit_sync_count: int = 0
    python_attention_wave_count: int = 0
    device_view_fallback_count: int = 0
    gpu_hit_device_attention_calls: int = 0
    dense_eligible_calls: int = 0
    dense_ineligible_calls: int = 0
    dense_corrupt_calls: int = 0
    dense_required_pages: int = 0
    dense_resident_pages: int = 0
    dense_staged_rows: int = 0
    dense_metadata_h2d_bytes: int = 0
    dense_query_clone_d2d_bytes: int = 0
    dense_guard_close_calls: int = 0
    dense_guard_wait_ms: float = 0.0
    query_positions_host_bridges: int = 0
    query_positions_d2h_bytes: int = 0
    dense_ineligible_reasons: dict = field(default_factory=dict)
    _attention_executions: dict = field(default_factory=dict, repr=False)
    _last_attention_execution: tuple = field(default=None, repr=False)
    _pending_attention: dict = field(default_factory=dict, repr=False)
    _last_attention_fence_id: str = field(default=None, repr=False)
    _route_event_sink: object = field(default=None, repr=False)
    _route_event_ids: dict = field(default_factory=dict, repr=False)

    def enable_attention_route_events(self, sink):
        """Attach an optional host-only diagnostic collector before execution."""
        if self._attention_executions:
            raise RuntimeError("attach Attention route events before the first call")
        self._route_event_sink = sink

    def record_attention_execution(self, *, engine, workload, execution_path,
                                   status, fallback_reason=None,
                                   residency_path=None, error=None,
                                   completion_fence=None, route_context=None,
                                   route_result=None, native_phase_binding=None, emit_route=True):
        key = (engine, workload, execution_path, status, fallback_reason,
               residency_path, error, native_phase_binding)
        if (status == "submitted" and completion_fence is not None
                and completion_fence.operation_id in self._pending_attention):
            raise ValueError("duplicate attention completion fence")
        if emit_route and self._route_event_sink is not None:
            event_id = self._route_event_sink.record({
                "engine": engine,
                "workload": workload,
                "execution_path": execution_path,
                "status": status,
                "route_result": (route_result if route_result is not None else
                                 "raised" if status == "failed" else "engine_returned"),
                "fallback": fallback_reason is not None,
                "fallback_reason": fallback_reason if fallback_reason is not None else "unavailable",
                "residency_path": residency_path if residency_path is not None else "unavailable",
                "cold_page_migration": (
                    residency_path == "cold_page_migration"
                    if residency_path is not None else "unavailable"
                ),
                "error": error if error is not None else "unavailable",
                "completion_fence_id": (
                    completion_fence.operation_id if completion_fence is not None
                    else "unavailable"
                ),
                "fence_pending": status == "submitted" and completion_fence is not None,
                "unresolved_error": False,
                **(route_context or {}),
            })
            if status == "submitted" and completion_fence is not None and event_id is not None:
                self._route_event_ids[completion_fence.operation_id] = event_id
        self._attention_executions[key] = self._attention_executions.get(key, 0) + 1
        self._last_attention_execution = key
        self._last_attention_fence_id = (
            completion_fence.operation_id if completion_fence is not None else None
        )
        if status == "submitted" and completion_fence is not None:
            self._pending_attention[completion_fence.operation_id] = (
                key, completion_fence
            )

    def pending_attention_fence_ids(self):
        return tuple(self._pending_attention)

    def record_dense_execution(self, **values):
        """A Dense reporting error must leave one failed call, never pending success."""
        before = sum(self._attention_executions.values())
        try:
            self.record_attention_execution(**values)
        except BaseException as error:
            if sum(self._attention_executions.values()) == before:
                sink = self._route_event_sink
                self._route_event_sink = None
                try:
                    self.record_attention_execution(**dict(
                        values, status="failed", completion_fence=None,
                        error=values.get("error") or type(error).__name__))
                finally:
                    self._route_event_sink = sink
            else:
                old = self._last_attention_execution
                self._attention_executions[old] -= 1
                if not self._attention_executions[old]:
                    del self._attention_executions[old]
                failed = old[:3] + ("failed",) + old[4:6] + (type(error).__name__,) + old[7:]
                self._attention_executions[failed] = self._attention_executions.get(failed, 0) + 1
                self._last_attention_execution = failed
                fence_id = self._last_attention_fence_id
                self._pending_attention.pop(fence_id, None)
                self._route_event_ids.pop(fence_id, None)
                self._last_attention_fence_id = None
            raise

    def confirm_attention_execution(self, fence_id):
        """Confirm one call only when its own CUDA completion Event is done."""
        pending = self._pending_attention.get(fence_id)
        if pending is None:
            return False
        key, fence = pending
        if fence.status == "failed":
            if key[3] != "failed":
                failed = key[:3] + ("failed",) + key[4:6] + (
                    type(fence.error).__name__ if fence.error is not None else None,
                ) + key[7:]
                self._attention_executions[key] -= 1
                if not self._attention_executions[key]:
                    del self._attention_executions[key]
                self._attention_executions[failed] = (
                    self._attention_executions.get(failed, 0) + 1
                )
                if self._last_attention_fence_id == fence_id:
                    self._last_attention_execution = failed
                self._pending_attention[fence_id] = (failed, fence)
            if self._route_event_sink is not None and fence_id in self._route_event_ids:
                self._route_event_sink.transition(
                    self._route_event_ids[fence_id], "failed",
                    type(fence.error).__name__ if fence.error is not None else "unavailable",
                    unresolved_error=fence.error is not None or fence.query_error is not None,
                )
            return False
        if (fence.status not in {"submitted", "completed"}
                or fence.error is not None or fence.cuda_event is None):
            if self._route_event_sink is not None and fence_id in self._route_event_ids:
                self._route_event_sink.transition(
                    self._route_event_ids[fence_id], "unresolved",
                    unresolved_error=fence.error is not None or fence.query_error is not None,
                )
            return False
        try:
            if not fence.wait_succeeded and not fence.cuda_event.query():
                return False
        except Exception as error:
            fence.query_error = error
            if self._route_event_sink is not None and fence_id in self._route_event_ids:
                self._route_event_sink.transition(
                    self._route_event_ids[fence_id], "unresolved", type(error).__name__,
                    unresolved_error=True,
                )
            return False
        confirmed = key[:3] + ("completed",) + key[4:]
        self._attention_executions[key] -= 1
        if not self._attention_executions[key]:
            del self._attention_executions[key]
        self._attention_executions[confirmed] = (
            self._attention_executions.get(confirmed, 0) + 1
        )
        if self._last_attention_fence_id == fence_id:
            self._last_attention_execution = confirmed
        fence.mark_completed()
        fence.cuda_event = None
        del self._pending_attention[fence_id]
        if self._route_event_sink is not None and fence_id in self._route_event_ids:
            self._route_event_sink.transition(
                self._route_event_ids.pop(fence_id), "completed"
            )
        return True

    def reap_completed_attention(self, limit=None):
        """Poll pending call Events without waiting; rotate unresolved calls fairly."""
        count = len(self._pending_attention)
        if limit is not None:
            count = min(count, int(limit))
        completed = 0
        for _ in range(count):
            fence_id = next(iter(self._pending_attention))
            completed += int(self.confirm_attention_execution(fence_id))
            if fence_id in self._pending_attention:
                pending = self._pending_attention.pop(fence_id)
                self._pending_attention[fence_id] = pending
        return completed

    def attention_execution_summary(self):
        if not self._attention_executions:
            return "unavailable"
        executions = [
            dict(self._execution_row(key), count=count)
            for key, count
            in self._attention_executions.items()
        ]
        configured = sum(item["count"] for item in executions
                         if item.get("selection_mode") == "configured_prefill")
        fallback = sum(item["count"] for item in executions if item["fallback_reason"] is not None)
        return {
            "schema_version": 2,
            "configured_prefill_calls": configured,
            "legacy_fallback_calls": fallback + configured,
            "total_calls": sum(item["count"] for item in executions),
            "fallback_calls": fallback,
            "failed_calls": sum(item["count"] for item in executions
                                if item["status"] == "failed"),
            # A submitted call without a registered Fence is still pending;
            # counting only the tracking map would hide missing completion proof.
            "pending_calls": (
                len(self._pending_attention)
                + sum(item["count"] for item in executions
                      if item["status"] == "submitted")
                - sum(key[3] == "submitted"
                      for key, _ in self._pending_attention.values())
            ),
            "unresolved_error_calls": sum(
                fence.error is not None or fence.query_error is not None
                for _, fence in self._pending_attention.values()
            ),
            "executions": executions,
            "last": self._execution_row(self._last_attention_execution),
        }

    @staticmethod
    def _execution_row(key):
        row = dict(zip(("engine", "workload", "execution_path", "status",
                        "fallback_reason", "residency_path", "error"), key[:7]))
        if key[7] is not None:
            row.update(zip(("requested", "selected", "selection_mode", "is_reference",
                            "completion_source", "returned_provider", "actual_attention_provider",
                            "returned_phase", "work_item_width", "native_tick", "native_op",
                            "attention_batch_size", "attention_operator_calls",
                            "attention_batch_sizes"), key[7]))
        return row

    @property
    def rgkv_selection_ratio(self):
        if not self.rgkv_pages_total:
            return 1.0
        return self.rgkv_pages_selected / float(self.rgkv_pages_total)

    @property
    def gpu_hit_rate(self):
        total = self.gpu_hits + self.cpu_hits
        return self.gpu_hits / float(total) if total else 1.0

    @property
    def cpu_hit_rate(self):
        total = self.gpu_hits + self.cpu_hits
        return self.cpu_hits / float(total) if total else 0.0

    def observe_rgkv_selection(
        self,
        *,
        pages_total,
        pages_selected,
        index_bytes=0,
        selection_enqueue_ms=0.0,
        score_ms=0.0,
        topk_ms=0.0,
        timing_sampled=False,
        cpu_sync_count=0,
        host_authority_page_checks=0,
    ):
        self.rgkv_pages_total += int(pages_total)
        self.rgkv_pages_selected += int(pages_selected)
        self.rgkv_selection_calls += 1
        self.rgkv_index_bytes = max(self.rgkv_index_bytes, int(index_bytes))
        self.rgkv_selection_enqueue_ms += float(selection_enqueue_ms)
        self.rgkv_score_ms += float(score_ms)
        self.rgkv_topk_ms += float(topk_ms)
        self.rgkv_timing_sampled = (
            self.rgkv_timing_sampled or bool(timing_sampled)
        )
        self.rgkv_cpu_sync_count += int(cpu_sync_count)
        self.rgkv_host_authority_page_checks += int(
            host_authority_page_checks
        )
        return self

    def observe_decode_execution(
        self,
        *,
        selected_metadata_d2h=0,
        selected_metadata_d2h_bytes=0,
        host_scalar_readbacks=0,
        explicit_sync_count=0,
        python_attention_wave_count=0,
        device_view_fallback_count=0,
        gpu_hit_device_attention_calls=0,
    ):
        """Accumulate explicit Decode execution-boundary observations.

        Callers provide already-known Host integers.  This helper intentionally
        accepts no tensor, so metrics collection cannot itself introduce a
        scalar readback or CUDA synchronization.
        """

        values = {
            "selected_metadata_d2h": selected_metadata_d2h,
            "selected_metadata_d2h_bytes": selected_metadata_d2h_bytes,
            "host_scalar_readbacks": host_scalar_readbacks,
            "explicit_sync_count": explicit_sync_count,
            "python_attention_wave_count": python_attention_wave_count,
            "device_view_fallback_count": device_view_fallback_count,
            "gpu_hit_device_attention_calls": gpu_hit_device_attention_calls,
        }
        normalized = {}
        for name, value in values.items():
            value = int(value)
            if value < 0:
                raise ValueError("{} must not be negative".format(name))
            normalized[name] = value
        for name, value in normalized.items():
            setattr(self, name, getattr(self, name) + value)
        return self

    def observe_attention_execution(
        self, *, engine, workload, execution_path, selected_view=None
    ):
        """Record successful execution from Host metadata only."""

        identity = {
            "engine": str(engine),
            "workload": str(workload),
            "execution_path": str(execution_path),
            "selected_view": selected_view,
        }
        self.last_attention_execution = identity.copy()
        for entry in self.attention_execution_counts:
            if all(entry[key] == value for key, value in identity.items()):
                entry["count"] += 1
                break
        else:
            self.attention_execution_counts.append({**identity, "count": 1})
        return self

    def observe_tier(
        self,
        *,
        gpu_cache=None,
        cpu_store=None,
        migration=None,
        operations=None
    ):
        """Publish one cumulative Active-Tier observation.

        Store-specific schemas are normalized here so reporting never has to
        guess whether an unprefixed ``used_bytes`` came from GPU or CPU.  The
        inputs are cumulative snapshots, not deltas; repeated observation is
        therefore idempotent for counters.  Unknown diagnostic fields remain
        available in their owning component and are intentionally ignored.
        """

        snapshots = (gpu_cache, cpu_store, migration, operations)
        if not any(item is not None for item in snapshots):
            raise ValueError("at least one tier observation is required")

        if gpu_cache is not None:
            for name in (
                "gpu_kv_capacity_bytes",
                "gpu_kv_used_bytes",
                "gpu_kv_free_bytes",
                "gpu_kv_peak_used_bytes",
                "gpu_kv_peak_used_pages",
                "gpu_kv_capacity_pages",
                "gpu_kv_used_pages",
                "gpu_kv_free_pages",
                "gpu_kv_high_watermark_bytes",
                "gpu_kv_low_watermark_bytes",
                "gpu_kv_high_watermark_pages",
                "gpu_kv_low_watermark_pages",
                "gpu_kv_above_high_watermark",
                "gpu_kv_below_low_watermark",
            ):
                if name in gpu_cache:
                    setattr(self, name, gpu_cache[name])

        if cpu_store is not None:
            layer_page_bytes = int(cpu_store.get("layer_page_bytes", 0))
            self.cpu_kv_capacity_bytes = int(
                cpu_store.get("capacity_bytes", 0)
            )
            self.cpu_kv_used_bytes = int(cpu_store.get("used_bytes", 0))
            self.cpu_kv_reserved_bytes = int(
                cpu_store.get("reserved_bytes", 0)
            )
            self.cpu_kv_free_bytes = int(cpu_store.get("free_bytes", 0))
            self.cpu_kv_peak_used_bytes = max(
                self.cpu_kv_peak_used_bytes, self.cpu_kv_used_bytes
            )
            self.cpu_kv_capacity_pages = int(cpu_store.get("slot_count", 0))
            self.cpu_kv_free_pages = int(cpu_store.get("free_slots", 0))
            if layer_page_bytes > 0:
                self.cpu_kv_used_pages = (
                    self.cpu_kv_used_bytes // layer_page_bytes
                )
                self.cpu_kv_reserved_pages = (
                    self.cpu_kv_reserved_bytes // layer_page_bytes
                )
            self.cpu_kv_high_watermark_bytes = int(
                cpu_store.get("high_watermark_bytes", 0)
            )
            self.cpu_kv_low_watermark_bytes = int(
                cpu_store.get("low_watermark_bytes", 0)
            )
            self.cpu_kv_above_high_watermark = bool(
                cpu_store.get("above_high_watermark", False)
            )
            self.cpu_kv_below_low_watermark = bool(
                cpu_store.get("below_low_watermark", False)
            )

        if migration is not None:
            for name in (
                "h2d_kv_bytes",
                "d2h_kv_bytes",
                "migration_failures",
                "migration_cancellations",
                "authority_changes",
            ):
                if name in migration:
                    setattr(self, name, int(migration[name]))

        if operations is not None:
            for name in (
                "gpu_hits",
                "cpu_hits",
                "prefetch_count",
                "prefetch_pages",
                "prefetch_bytes",
                "prefetch_wait_ms",
                "prefetch_timeouts",
                "eviction_count",
                "eviction_pages",
                "eviction_bytes",
                "tier_version_mismatches",
                "thrashing_count",
                "thrash_window_operations",
            ):
                if name in operations:
                    setattr(self, name, operations[name])

        self.tier_metrics_sampled = True
        return self

    def as_dict(self):
        result = {
            item.name: getattr(self, item.name)
            for item in fields(self) if not item.name.startswith("_")
        }
        # Legacy aliases share the authoritative completion ledger; they must
        # not report empty successful-call counters alongside real executions.
        summary = self.attention_execution_summary()
        if isinstance(summary, dict):
            result["attention_execution_counts"] = summary["executions"]
            result["last_attention_execution"] = summary["last"]
        result["rgkv_selection_ratio"] = self.rgkv_selection_ratio
        # Canonical RGKV metric spelling; retain the older cumulative names
        # as compatibility fields in the same schema revision.
        result["rgkv_total_pages"] = int(self.rgkv_pages_total)
        result["rgkv_selected_pages"] = int(self.rgkv_pages_selected)
        result["gpu_hit_rate"] = self.gpu_hit_rate
        result["cpu_hit_rate"] = self.cpu_hit_rate
        return result
