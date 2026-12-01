# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
SimulatedTierManager: Simulated storage secondary tier for benchmarking.

Tracks block existence in an in-memory dictionary (no content stored).
All read operations return zero tensors. Configurable delays simulate
real storage latency for lookups, reads, and writes.
"""

import functools
import threading
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobMetadata,
    JobResult,
    RequestOffloadingContext,
    ScheduleEndContext,
    SecondaryTierManager,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool
from vllm.v1.kv_offload.tiering.sim.io import (
    BandwidthLimiter,
    _load_block,
    _store_block,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

# Adaptive ratio (v10). The ratio is the prefill:load split of routed requests
# (odds), so the prefill fraction is ratio / (1 + ratio): [0.02, 50] -> ~2% ..
# ~98% prefill. Each request is timed from its routing decision until its own
# work (load or prefill, no decode) is done; its queue speed is
# (unprocessed tokens ahead of it in the queue + its own tokens) / elapsed.
# Progress is tracked per loaded block and per scheduled prefill chunk. Every
# update interval the ratio moves toward mean(prefill speed) / mean(load speed)
# over the last ratio_window_size requests of each queue, smoothed in log space
# by ratio_smoothing_alpha (1 = jump to the measured ratio). If a queue got no
# new samples while hit requests were being routed, the ratio is nudged toward
# it by _NUDGE so it gets traffic again.
_NUDGE = 1.25
_RATIO_MIN = 0.02
_RATIO_MAX = 50.0

_PATH_PREFILL = "prefill"
_PATH_LOAD = "load"


@dataclass
class _QueueEntry:
    path: str
    # time.monotonic() when the request entered the queue.
    start: float
    tokens_ahead: int
    own_tokens: int
    # Load path only: missed blocks prefilled after the load completes.
    tail_blocks: int = 0
    # Own tokens already processed (loaded or scheduled for prefill).
    done_tokens: int = 0


class SimAsyncLookupManager(AsyncLookupManager):
    """Async lookup manager for SimulatedTierManager."""

    def __init__(self, tier: "SimulatedTierManager", tier_type: str) -> None:
        super().__init__(tier_type=tier_type)
        self._tier = tier

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        tier = self._tier
        if tier._lookup_delay_s > 0:
            time.sleep(tier._lookup_delay_s * len(keys))
        with tier._stored_keys_lock:
            hits = [key in tier._stored_keys for key in keys]
            stored_count = sum(hits)
            request_blocks = len(keys)

            tier._total_lookup_blocks += request_blocks
            tier._storage_hit_blocks += stored_count
            tier._lookup_call_count += 1

            if tier._lookup_call_count % tier._stats_log_interval == 0:
                s_total = tier._total_lookup_blocks
                s_hits = tier._storage_hit_blocks
                s_prefill = tier._forced_prefill_blocks
                s_hit_pct = 100.0 * s_hits / s_total if s_total else 0.0
                s_pfx_pct = 100.0 * s_prefill / s_total if s_total else 0.0
                logger.info(
                    "SimulatedTierManager stats: "
                    "total_lookups=%d, storage_hits=%d (%.1f%%), "
                    "forced_prefill=%d (%.1f%%), "
                    "prefill_ratio=%.2f",
                    s_total,
                    s_hits,
                    s_hit_pct,
                    s_prefill,
                    s_pfx_pct,
                    tier._prefill_ratio,
                )

            if not tier._enable_queue_balancing:
                return hits

            req_id = req_context.req_id
            path = tier._req_path.get(req_id)
            if path is None:
                path = tier._route(req_id, request_blocks, stored_count)

            if path == _PATH_PREFILL:
                return [False] * request_blocks
            return hits


class SimulatedTierManager(SecondaryTierManager):
    """
    Simulated storage tier for benchmarking offloading overhead.

    Stores only block keys (not content) in a dictionary. Reads return
    zeros. Configurable delays on lookup, read, and write operations
    simulate real storage latency.
    """

    medium: ClassVar[str] = "SIM"

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        lookup_delay_ms: float = 0.0,
        read_bandwidth_mb_s: float = 1000.0,
        write_bandwidth_mb_s: float = 1000.0,
        read_overhead_ms: float = 0.0,
        write_overhead_ms: float = 0.0,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_queue_balancing: bool = True,
        ratio_init: float = 1.0,
        ratio_update_interval_s: float = 3.0,
        ratio_window_size: int = 50,
        ratio_smoothing_alpha: float = 0.3,
    ):
        super().__init__(offloading_spec, primary_kv_view, tier_type)

        self._lookup_delay_s = lookup_delay_ms / 1000.0
        self._read_overhead_s = read_overhead_ms / 1000.0
        self._write_overhead_s = write_overhead_ms / 1000.0

        assert primary_kv_view.strides is not None, (
            "primary_kv_view.strides cannot be None"
        )
        self._block_size: int = primary_kv_view.strides[0]
        self._tokens_per_block = int(offloading_spec.tokens_per_block[0])

        self._read_limiter = BandwidthLimiter(read_bandwidth_mb_s * 1024 * 1024)
        self._write_limiter = BandwidthLimiter(write_bandwidth_mb_s * 1024 * 1024)

        self.locality = None
        self._stored_keys: set[OffloadKey] = set()
        self._stored_keys_lock = threading.Lock()

        self._enable_queue_balancing = enable_queue_balancing
        self._prefill_ratio: float = float(ratio_init)
        self._ratio_update_interval_s = ratio_update_interval_s
        assert 0.0 < ratio_smoothing_alpha <= 1.0, (
            "ratio_smoothing_alpha must be in (0, 1]"
        )
        self._ratio_alpha = float(ratio_smoothing_alpha)
        # Queue-balancing state below is guarded by _stored_keys_lock since
        # batch_lookup runs on the lookup thread.
        # req_id -> path chosen at the routing decision (sticky).
        self._req_path: dict[str, str] = {}
        # Requests currently waiting in / being processed by a queue.
        self._req_queue: dict[str, _QueueEntry] = {}
        # Unprocessed tokens of all requests currently in each queue.
        self._queue_tokens: dict[str, int] = {_PATH_PREFILL: 0, _PATH_LOAD: 0}
        # Last ratio_window_size (speed tok/s, tokens_ahead) samples per queue.
        self._speeds: dict[str, deque[tuple[float, int]]] = {
            _PATH_PREFILL: deque(maxlen=ratio_window_size),
            _PATH_LOAD: deque(maxlen=ratio_window_size),
        }
        self._new_samples: dict[str, int] = {_PATH_PREFILL: 0, _PATH_LOAD: 0}
        # Requests with storage hits routed since the last ratio update.
        self._routed_since_update: int = 0
        self._last_ratio_update: float = time.monotonic()
        # Credit accumulator for the deterministic prefill/load split.
        self._route_credit: float = 0.0
        self._reqs_with_pending_loads: set[str] = set()
        self._load_job_req: dict[int, str] = {}
        self._req_pending_load_jobs: dict[str, int] = {}

        self._total_lookup_blocks: int = 0
        self._storage_hit_blocks: int = 0
        self._forced_prefill_blocks: int = 0
        self._lookup_call_count: int = 0
        self._stats_log_interval: int = 100

        self._pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_sim",
        )
        self._lookup_manager = SimAsyncLookupManager(
            tier=self, tier_type=self.tier_type
        )

        self.events: list[OffloadingEvent] | None = None
        self._store_job_keys: dict[JobId, list[OffloadKey]] = {}

        logger.info(
            "SimulatedTierManager initialized: lookup=%.1fms, "
            "read_bw=%.1f MB/s, write_bw=%.1f MB/s, "
            "read_overhead=%.1fms, write_overhead=%.1fms, "
            "threads=%d+%d, queue_balancing=%s, ratio_init=%.2f, "
            "ratio_update_interval_s=%.1f, ratio_window_size=%d, "
            "ratio_smoothing_alpha=%.2f",
            lookup_delay_ms,
            read_bandwidth_mb_s,
            write_bandwidth_mb_s,
            read_overhead_ms,
            write_overhead_ms,
            n_read_threads,
            n_write_threads,
            enable_queue_balancing,
            ratio_init,
            ratio_update_interval_s,
            ratio_window_size,
            ratio_smoothing_alpha,
        )

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: JobMetadata) -> None:
        if self.events is not None:
            self._store_job_keys[job_metadata.job_id] = list(job_metadata.keys)
        if self._write_overhead_s > 0:
            self._write_limiter.reserve_overhead(self._write_overhead_s)
        tasks = (
            functools.partial(
                _store_block,
                key,
                self._primary_kv_view,
                int(bid) * self._block_size,
                self._block_size,
                self._write_limiter,
                self._stored_keys,
                self._stored_keys_lock,
            )
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids)
        )
        self._pool.enqueue_store(job_metadata.job_id, len(job_metadata.keys), tasks)

    @override
    def submit_load(self, job_metadata: JobMetadata) -> None:
        req_id = job_metadata.req_context.req_id
        self._load_job_req[job_metadata.job_id] = req_id
        self._req_pending_load_jobs[req_id] = (
            self._req_pending_load_jobs.get(req_id, 0) + 1
        )
        self._reqs_with_pending_loads.add(req_id)
        if self._read_overhead_s > 0:
            self._read_limiter.reserve_overhead(self._read_overhead_s)
        load_fn = (
            functools.partial(self._load_block_tracked, req_id)
            if self._enable_queue_balancing
            else _load_block
        )
        tasks = (
            functools.partial(
                load_fn,
                key,
                self._primary_kv_view,
                int(bid) * self._block_size,
                self._block_size,
                self._read_limiter,
                self._stored_keys,
                self._stored_keys_lock,
            )
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids)
        )
        self._pool.enqueue_load(job_metadata.job_id, len(job_metadata.keys), tasks)

    def _load_block_tracked(self, req_id: str, *args) -> None:
        _load_block(*args)
        self._add_progress(req_id, _PATH_LOAD, self._tokens_per_block)

    def _add_progress(self, req_id: str, path: str, num_tokens: int) -> None:
        with self._stored_keys_lock:
            entry = self._req_queue.get(req_id)
            if entry is None or entry.path != path:
                return
            delta = min(num_tokens, entry.own_tokens - entry.done_tokens)
            if delta > 0:
                entry.done_tokens += delta
                self._queue_tokens[path] -= delta

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = []
        for job_id, success in self._pool.get_finished():
            if self.events is not None:
                keys = self._store_job_keys.pop(job_id, None)
                if success and keys and self.medium is not None:
                    self.events.append(
                        OffloadingEvent(
                            keys=keys,
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                        )
                    )
            req_id = self._load_job_req.pop(job_id, None)
            if req_id is not None:
                remaining = self._req_pending_load_jobs.get(req_id, 1) - 1
                if remaining <= 0:
                    self._req_pending_load_jobs.pop(req_id, None)
                    self._reqs_with_pending_loads.discard(req_id)
                    if self._enable_queue_balancing:
                        self._on_load_done(req_id)
                else:
                    self._req_pending_load_jobs[req_id] = remaining
            results.append(JobResult(job_id=job_id, success=success))
        if self._enable_queue_balancing:
            self._maybe_update_ratio()
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def drain_jobs(self) -> None:
        self._pool.wait_idle()

    def _route(self, req_id: str, request_blocks: int, stored_count: int) -> str:
        """Pick a path for a request's first lookup and enqueue it there.

        Caller holds _stored_keys_lock.
        """
        if stored_count == 0:
            path = _PATH_PREFILL
        else:
            # Deterministic split: send ratio/(1+ratio) of routed requests
            # to prefill via a credit accumulator.
            self._routed_since_update += 1
            self._route_credit += self._prefill_ratio / (1.0 + self._prefill_ratio)
            if self._route_credit >= 1.0:
                self._route_credit -= 1.0
                path = _PATH_PREFILL
                self._forced_prefill_blocks += stored_count
                logger.info(
                    "Queue balancing: forcing prefill for req %s (%d blocks). "
                    "ratio=%.2f, prefill_q=%d tok, load_q=%d tok",
                    req_id,
                    request_blocks,
                    self._prefill_ratio,
                    self._queue_tokens[_PATH_PREFILL],
                    self._queue_tokens[_PATH_LOAD],
                )
            else:
                path = _PATH_LOAD
        self._req_path[req_id] = path
        tpb = self._tokens_per_block
        if path == _PATH_PREFILL:
            self._enqueue(req_id, path, time.monotonic(), request_blocks * tpb)
        else:
            self._enqueue(
                req_id,
                path,
                time.monotonic(),
                stored_count * tpb,
                tail_blocks=request_blocks - stored_count,
            )
        return path

    def _enqueue(
        self,
        req_id: str,
        path: str,
        start: float,
        own_tokens: int,
        tail_blocks: int = 0,
    ) -> None:
        """Add a request to a queue. Caller holds _stored_keys_lock."""
        self._req_queue[req_id] = _QueueEntry(
            path=path,
            start=start,
            tokens_ahead=self._queue_tokens[path],
            own_tokens=own_tokens,
            tail_blocks=tail_blocks,
        )
        self._queue_tokens[path] += own_tokens

    def _finish(self, req_id: str, now: float, record: bool) -> _QueueEntry | None:
        """Remove a request from its queue, recording its queue speed.

        Caller holds _stored_keys_lock.
        """
        entry = self._req_queue.pop(req_id, None)
        if entry is None:
            return None
        self._queue_tokens[entry.path] -= entry.own_tokens - entry.done_tokens
        elapsed = now - entry.start
        if record and elapsed > 0:
            speed = (entry.tokens_ahead + entry.own_tokens) / elapsed
            self._speeds[entry.path].append((speed, entry.tokens_ahead))
            self._new_samples[entry.path] += 1
        return entry

    def _on_load_done(self, req_id: str) -> None:
        with self._stored_keys_lock:
            entry = self._req_queue.get(req_id)
            if entry is None or entry.path != _PATH_LOAD:
                return
            now = time.monotonic()
            self._finish(req_id, now, record=True)
            if entry.tail_blocks > 0:
                self._enqueue(
                    req_id,
                    _PATH_PREFILL,
                    now,
                    entry.tail_blocks * self._tokens_per_block,
                )

    def _maybe_update_ratio(self) -> None:
        now = time.monotonic()
        if now - self._last_ratio_update < self._ratio_update_interval_s:
            return

        with self._stored_keys_lock:
            self._last_ratio_update = now
            sp = self._speeds[_PATH_PREFILL]
            sl = self._speeds[_PATH_LOAD]
            new_p = self._new_samples[_PATH_PREFILL]
            new_l = self._new_samples[_PATH_LOAD]
            routed = self._routed_since_update
            v_prefill = sum(s for s, _ in sp) / len(sp) if sp else 0.0
            v_load = sum(s for s, _ in sl) / len(sl) if sl else 0.0
            ahead_p = sum(a for _, a in sp) / len(sp) if sp else 0.0
            ahead_l = sum(a for _, a in sl) / len(sl) if sl else 0.0

            old = self._prefill_ratio
            if new_p and new_l:
                action = "speed"
                # Geometric smoothing: log-ratio is an EMA of the measured one.
                alpha = self._ratio_alpha
                ratio = old ** (1.0 - alpha) * (v_prefill / v_load) ** alpha
            elif routed and new_p:
                action = "nudge->load"
                ratio = old / _NUDGE
            elif routed and new_l:
                action = "nudge->prefill"
                ratio = old * _NUDGE
            else:
                action = "hold"
                ratio = old
            self._prefill_ratio = min(max(ratio, _RATIO_MIN), _RATIO_MAX)

            self._new_samples = {_PATH_PREFILL: 0, _PATH_LOAD: 0}
            self._routed_since_update = 0
            q_prefill = self._queue_tokens[_PATH_PREFILL]
            q_load = self._queue_tokens[_PATH_LOAD]

        logger.info(
            "Adaptive ratio: %.2f -> %.2f (%s, V_prefill=%.1f tok/s, "
            "V_load=%.1f tok/s, n_prefill=%d (+%d), n_load=%d (+%d), "
            "ahead_prefill=%.0f tok, ahead_load=%.0f tok, routed=%d, "
            "prefill_q=%d tok, load_q=%d tok, prefill_fraction=%.3f)",
            old,
            self._prefill_ratio,
            action,
            v_prefill,
            v_load,
            len(sp),
            new_p,
            len(sl),
            new_l,
            ahead_p,
            ahead_l,
            routed,
            q_prefill,
            q_load,
            self._prefill_ratio / (1.0 + self._prefill_ratio),
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        self._lookup_manager.cleanup(req_id)
        self._reqs_with_pending_loads.discard(req_id)
        self._req_pending_load_jobs.pop(req_id, None)
        with self._stored_keys_lock:
            self._req_path.pop(req_id, None)
            entry = self._req_queue.get(req_id)
            if entry is not None:
                # A prefill still queued finished without a later step (e.g.
                # one output token); a load still queued never completed.
                self._finish(
                    req_id, time.monotonic(), record=entry.path == _PATH_PREFILL
                )

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        for req_id, num_tokens in (context.prefill_scheduled_tokens or {}).items():
            self._add_progress(req_id, _PATH_PREFILL, num_tokens)
        if context.prefill_done_req_ids:
            now = time.monotonic()
            with self._stored_keys_lock:
                for req_id in context.prefill_done_req_ids:
                    entry = self._req_queue.get(req_id)
                    if entry is not None and entry.path == _PATH_PREFILL:
                        self._finish(req_id, now, record=True)
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        total = self._total_lookup_blocks
        hits = self._storage_hit_blocks
        prefill = self._forced_prefill_blocks
        if total > 0:
            hit_pct = 100.0 * hits / total
            prefill_pct = 100.0 * prefill / total
        else:
            hit_pct = prefill_pct = 0.0
        logger.info(
            "SimulatedTierManager stats: "
            "total_lookups=%d, storage_hits=%d (%.1f%%), "
            "forced_prefill=%d (%.1f%%), "
            "final_prefill_ratio=%.2f",
            total,
            hits,
            hit_pct,
            prefill,
            prefill_pct,
            self._prefill_ratio,
        )
        self._lookup_manager.shutdown()
        self._pool.shutdown(wait=True)
