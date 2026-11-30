# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
SimulatedTierManager: Simulated storage secondary tier for benchmarking.

Tracks block existence in an in-memory dictionary (no content stored).
All read operations return zero tensors. Configurable delays simulate
real storage latency for lookups, reads, and writes.
"""

import functools
import math
import threading
import time
from collections.abc import Iterable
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

# Adaptive ratio (v9). The ratio is the prefill:load split of routed requests
# (odds), so the prefill fraction is ratio / (1 + ratio): [0.02, 50] -> ~2% ..
# ~98% prefill. It is tuned by hill climbing on the mean end-to-end latency per
# prompt block of all finished requests: each window it moves by a factor of
# step (or 1/step), keeping its direction while latency improves and reversing
# when it gets worse.
# Adaptive step (v9): in log space the step grows by _STEP_GROW on every move
# in the same direction (up to _STEP_MAX) and shrinks by _STEP_SHRINK on every
# reversal (down to _STEP_MIN), so the climber travels fast along a consistent
# gradient and settles when it oscillates around the optimum.
_STEP_INIT = 1.25
_STEP_MIN = 1.05
_STEP_MAX = 2.0
_STEP_GROW = 1.6
_STEP_SHRINK = 0.5
_RATIO_MIN = 0.02
_RATIO_MAX = 50.0

_PATH_PREFILL = "prefill"
_PATH_LOAD = "load"


class SimAsyncLookupManager(AsyncLookupManager):
    """Async lookup manager for SimulatedTierManager."""

    def __init__(self, tier: "SimulatedTierManager", tier_type: str) -> None:
        super().__init__(tier_type=tier_type)
        self._tier = tier

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        if self._tier._lookup_delay_s > 0:
            time.sleep(self._tier._lookup_delay_s * len(keys))
        with self._tier._stored_keys_lock:
            hits = [key in self._tier._stored_keys for key in keys]
            stored_count = sum(hits)
            request_blocks = len(keys)

            self._tier._total_lookup_blocks += request_blocks
            req_blocks = self._tier._req_blocks
            req_blocks[req_context.req_id] = max(
                req_blocks.get(req_context.req_id, 0), request_blocks
            )
            self._tier._storage_hit_blocks += stored_count
            self._tier._lookup_call_count += 1

            if self._tier._lookup_call_count % self._tier._stats_log_interval == 0:
                s_total = self._tier._total_lookup_blocks
                s_hits = self._tier._storage_hit_blocks
                s_prefill = self._tier._forced_prefill_blocks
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
                    self._tier._prefill_ratio,
                )

            if self._tier._enable_queue_balancing and stored_count > 0:
                tier = self._tier
                prior = tier._req_path.get(req_context.req_id)
                if prior is not None:
                    # Sticky routing: a request re-looked-up keeps its path.
                    path = prior[0]
                else:
                    # Deterministic split: send ratio/(1+ratio) of routed
                    # requests to prefill via a credit accumulator.
                    tier._route_credit += tier._prefill_ratio / (
                        1.0 + tier._prefill_ratio
                    )
                    if tier._route_credit >= 1.0:
                        tier._route_credit -= 1.0
                        path = _PATH_PREFILL
                    else:
                        path = _PATH_LOAD
                    tier._req_path[req_context.req_id] = (path, time.monotonic())

                if path == _PATH_PREFILL:
                    if prior is None:
                        tier._prefill_queue_blocks += request_blocks
                        tier._req_prefill_blocks[req_context.req_id] = (
                            tier._req_prefill_blocks.get(req_context.req_id, 0)
                            + request_blocks
                        )
                        tier._forced_prefill_blocks += stored_count
                        logger.info(
                            "Queue balancing: forcing prefill for req %s "
                            "(%d blocks). ratio=%.2f, load_q=%d",
                            req_context.req_id,
                            request_blocks,
                            tier._prefill_ratio,
                            len(tier._pool._load_q),
                        )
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
        ratio_min_samples: int = 20,
    ):
        super().__init__(offloading_spec, primary_kv_view, tier_type)

        self._lookup_delay_s = lookup_delay_ms / 1000.0
        self._read_overhead_s = read_overhead_ms / 1000.0
        self._write_overhead_s = write_overhead_ms / 1000.0

        assert primary_kv_view.strides is not None, (
            "primary_kv_view.strides cannot be None"
        )
        self._block_size: int = primary_kv_view.strides[0]

        self._read_limiter = BandwidthLimiter(read_bandwidth_mb_s * 1024 * 1024)
        self._write_limiter = BandwidthLimiter(write_bandwidth_mb_s * 1024 * 1024)

        self.locality = None
        self._stored_keys: set[OffloadKey] = set()
        self._stored_keys_lock = threading.Lock()

        self._enable_queue_balancing = enable_queue_balancing
        self._prefill_ratio: float = float(ratio_init)
        self._ratio_update_interval_s = ratio_update_interval_s
        self._ratio_min_samples = int(ratio_min_samples)
        # req_id -> (path, routing decision time); set in batch_lookup.
        self._req_path: dict[str, tuple[str, float]] = {}
        # req_id -> prompt blocks seen at lookup (normalizes latency).
        self._req_blocks: dict[str, int] = {}
        # Current window: all finished requests (latency sum, block sum,
        # count) plus per-path latencies for diagnostics.
        self._win_latency_sum: float = 0.0
        self._win_blocks: int = 0
        self._win_n: int = 0
        self._win_path_latency: dict[str, list[float]] = {
            _PATH_PREFILL: [],
            _PATH_LOAD: [],
        }
        # Hill-climbing state.
        self._j_prev: float | None = None
        self._climb_dir: int = 1
        # Current step size in log space (multiplicative factor = exp(step)).
        self._climb_step: float = math.log(_STEP_INIT)
        self._last_ratio_update: float = time.monotonic()
        # Credit accumulator for the deterministic prefill/load split.
        self._route_credit: float = 0.0
        self._prefill_queue_blocks: int = 0
        self._req_prefill_blocks: dict[str, int] = {}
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
            "ratio_update_interval_s=%.1f, ratio_min_samples=%d",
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
            self._ratio_min_samples,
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
        tasks = (
            functools.partial(
                _load_block,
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

    def _maybe_update_ratio(self) -> None:
        now = time.monotonic()
        if now - self._last_ratio_update < self._ratio_update_interval_s:
            return

        with self._stored_keys_lock:
            n = self._win_n
            # Keep accumulating until the window has enough finished requests.
            if n < self._ratio_min_samples or self._win_blocks == 0:
                return
            self._last_ratio_update = now

            j = self._win_latency_sum / self._win_blocks
            lat_p = self._win_path_latency[_PATH_PREFILL]
            lat_l = self._win_path_latency[_PATH_LOAD]
            t_prefill = sum(lat_p) / len(lat_p) if lat_p else 0.0
            t_load = sum(lat_l) / len(lat_l) if lat_l else 0.0
            n_prefill, n_load = len(lat_p), len(lat_l)

            j_prev = self._j_prev
            if j_prev is None:
                # First move: head toward the path that finishes faster.
                if lat_p and lat_l and t_load < t_prefill:
                    self._climb_dir = -1
                else:
                    self._climb_dir = 1
            elif j > j_prev:
                # The last move made latency worse: reverse and shrink.
                self._climb_dir = -self._climb_dir
                self._climb_step = max(
                    self._climb_step * _STEP_SHRINK, math.log(_STEP_MIN)
                )
            else:
                # The last move helped: keep going and grow.
                self._climb_step = min(
                    self._climb_step * _STEP_GROW, math.log(_STEP_MAX)
                )
            self._j_prev = j

            old = self._prefill_ratio
            self._prefill_ratio = min(
                max(
                    old * math.exp(self._climb_dir * self._climb_step),
                    _RATIO_MIN,
                ),
                _RATIO_MAX,
            )

            self._win_latency_sum = 0.0
            self._win_blocks = 0
            self._win_n = 0
            self._win_path_latency = {_PATH_PREFILL: [], _PATH_LOAD: []}

        logger.info(
            "Adaptive ratio: %.2f -> %.2f (T_prefill=%.3fs, T_load=%.3fs, "
            "J=%.5fs/blk, J_prev=%s, dir=%+d, step=x%.3f, n=%d, n_prefill=%d, "
            "n_load=%d, prefill_fraction=%.3f)",
            old,
            self._prefill_ratio,
            t_prefill,
            t_load,
            j,
            f"{j_prev:.5f}" if j_prev is not None else "none",
            self._climb_dir,
            math.exp(self._climb_step),
            n,
            n_prefill,
            n_load,
            self._prefill_ratio / (1.0 + self._prefill_ratio),
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)
        self._reqs_with_pending_loads.discard(req_context.req_id)
        self._req_pending_load_jobs.pop(req_context.req_id, None)
        with self._stored_keys_lock:
            path_info = self._req_path.pop(req_context.req_id, None)
            blocks = self._req_blocks.pop(req_context.req_id, 0)
            arrival = req_context.arrival_time
            if arrival is not None and blocks > 0:
                latency = time.time() - arrival
                self._win_latency_sum += latency
                self._win_blocks += blocks
                self._win_n += 1
                if path_info is not None:
                    self._win_path_latency[path_info[0]].append(latency)
            prefill_blocks = self._req_prefill_blocks.pop(req_context.req_id, 0)
            if prefill_blocks:
                self._prefill_queue_blocks -= prefill_blocks

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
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
