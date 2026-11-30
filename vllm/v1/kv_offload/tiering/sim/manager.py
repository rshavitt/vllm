# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SimulatedTierManager: Simulated storage secondary tier for benchmarking.

Ported from sim-tier-26-queue-balance-9 (vLLM v0.26) to vLLM v0.31 for running
the v7.24 co-depletion controller (study_queue/codeplete.py) on simulated
storage. The storage model is unchanged from the v0.26 sim tier:

- Block existence is tracked in an in-memory set (no content stored).
- Reads write zeros into the primary (CPU) slots.
- One shared BandwidthLimiter per direction models a bandwidth-limited pipe;
  each block is one task, so a job's blocks occupy consecutive pipe slots.
- read/write_overhead_ms is a per-job setup cost that pushes the pipe back.
- lookup_delay_ms is a per-key lookup delay on the async lookup thread.

The queue-balance logic of the v0.26 branches is removed: this tier always
returns real hits. The fetch-vs-recompute decision is made by the connector
(codeplete via max_load_tokens), not by the tier.

Each load job is reported to study_queue.physical_fs (sim_read_started /
sim_read_finished) so the controller's online storage-rate trackers see the
same per-read completions they see from the fs tier.
"""

import functools
import threading
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    RequestOffloadingContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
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
            tier._total_lookup_blocks += len(keys)
            tier._storage_hit_blocks += sum(hits)
            tier._lookup_call_count += 1
            if tier._lookup_call_count % tier._stats_log_interval == 0:
                tier._log_stats("SimulatedTierManager stats")
        return hits


class _SimReadJob:
    """Per-load-job timing state shared by the job's block tasks."""

    __slots__ = ("req_id", "nbytes", "remaining", "t0", "lock")

    def __init__(self, req_id: str, n_blocks: int, block_size: int) -> None:
        self.req_id = req_id
        self.nbytes = n_blocks * block_size
        self.remaining = n_blocks
        self.t0: float | None = None
        self.lock = threading.Lock()


class SimulatedTierManager(SecondaryTierManager):
    """Simulated storage tier for benchmarking offloading overhead.

    Stores only block keys (not content) in a set. Reads return zeros.
    Configurable bandwidths and overheads simulate real storage latency.
    """

    medium: ClassVar[Medium] = Medium.STORAGE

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
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
    ):
        super().__init__(
            offloading_spec, primary_kv_view, tier_type, backpressure_detector
        )

        self._lookup_delay_s = lookup_delay_ms / 1000.0
        self._read_overhead_s = read_overhead_ms / 1000.0
        self._write_overhead_s = write_overhead_ms / 1000.0
        self._block_size: int = self.block_size_bytes

        self._read_limiter = BandwidthLimiter(read_bandwidth_mb_s * 1024 * 1024)
        self._write_limiter = BandwidthLimiter(write_bandwidth_mb_s * 1024 * 1024)

        self._stored_keys: set[OffloadKey] = set()
        self._stored_keys_lock = threading.Lock()

        self._total_lookup_blocks: int = 0
        self._storage_hit_blocks: int = 0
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
        self._job_block_counts: dict[JobId, int] = {}

        logger.info(
            "SimulatedTierManager initialized: lookup=%.1fms, "
            "read_bw=%.1f MB/s, write_bw=%.1f MB/s, "
            "read_overhead=%.1fms, write_overhead=%.1fms, "
            "threads=%d+%d, queue_balancing=False (codeplete controller)",
            lookup_delay_ms,
            read_bandwidth_mb_s,
            write_bandwidth_mb_s,
            read_overhead_ms,
            write_overhead_ms,
            n_read_threads,
            n_write_threads,
        )

    def _log_stats(self, prefix: str) -> None:
        total = self._total_lookup_blocks
        hits = self._storage_hit_blocks
        hit_pct = 100.0 * hits / total if total else 0.0
        # forced_prefill is kept (always 0) so the stats-line format matches the
        # v0.26 sim tier parsed by the experiment scripts. Controller DIRECT
        # decisions are recorded in the codeplete decision log instead.
        logger.info(
            "%s: total_lookups=%d, storage_hits=%d (%.1f%%), forced_prefill=0 (0.0%%)",
            prefix,
            total,
            hits,
            hit_pct,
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
    def submit_store(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        if self.events is not None:
            self._store_job_keys[job_metadata.job_id] = keys
        self._job_block_counts[job_metadata.job_id] = len(keys)
        if self._write_overhead_s > 0:
            self._write_limiter.reserve_overhead(self._write_overhead_s)
        tasks = [
            functools.partial(
                _store_block,
                key,
                self._primary_kv_view,
                int(cid) * self._block_size,
                self._block_size,
                self._write_limiter,
                self._stored_keys,
                self._stored_keys_lock,
            )
            for key, cid in zip(keys, job_metadata.chunk_ids)
        ]
        self._pool.enqueue_store(job_metadata.job_id, len(tasks), tasks)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        from vllm.v1.study_queue.physical_fs import (
            sim_read_finished,
            sim_read_started,
        )
        from vllm.v1.study_queue.trace import emit, phase

        job_id = job_metadata.job_id
        req_id = job_metadata.req_context.req_id
        keys = list(job_metadata.keys)
        n_blocks = len(keys)
        self._job_block_counts[job_id] = n_blocks
        # Same queue events the fs tier emits (fs/manager.py submit_load).
        emit(
            "physical_fs_read_queued",
            request_id=req_id,
            job_id=job_id,
            blocks=n_blocks,
            logical_bytes=n_blocks * self._block_size,
        )
        phase(req_id, "fs_queued", job_id=job_id)

        if self._read_overhead_s > 0:
            self._read_limiter.reserve_overhead(self._read_overhead_s)

        job = _SimReadJob(req_id, n_blocks, self._block_size)

        def block_task(key: OffloadKey, offset: int) -> None:
            with job.lock:
                if job.t0 is None:
                    job.t0 = sim_read_started(req_id, job_id, job.nbytes)
            try:
                _load_block(
                    key,
                    self._primary_kv_view,
                    offset,
                    self._block_size,
                    self._read_limiter,
                    self._stored_keys,
                    self._stored_keys_lock,
                )
            finally:
                with job.lock:
                    job.remaining -= 1
                    last = job.remaining == 0
                if last:
                    assert job.t0 is not None
                    sim_read_finished(req_id, job_id, job.nbytes, job.t0)

        tasks = [
            functools.partial(block_task, key, int(cid) * self._block_size)
            for key, cid in zip(keys, job_metadata.chunk_ids)
        ]
        self._pool.enqueue_load(job_id, len(tasks), tasks)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = []
        for job_id, success, transfer_time in self._pool.get_finished():
            block_count = self._job_block_counts.pop(job_id, 0)
            transfer_bytes = block_count * self._block_size if block_count else None
            if self.events is not None:
                keys = self._store_job_keys.pop(job_id, None)
                if success and keys:
                    self.events.append(
                        OffloadingEvent(
                            keys=keys,
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                        )
                    )
            results.append(
                JobResult(
                    job_id=job_id,
                    success=success,
                    transfer_time=transfer_time,
                    transfer_bytes=transfer_bytes,
                )
            )
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def drain_jobs(self) -> None:
        self._pool.wait_idle()

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        self._log_stats("SimulatedTierManager stats")
        self._lookup_manager.shutdown()
        self._pool.shutdown(wait=True)
