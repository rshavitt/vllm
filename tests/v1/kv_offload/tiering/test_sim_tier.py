# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Unit tests for SimulatedTierManager.

Tests verify:
1. Lookup returns RETRY on first call, HIT/MISS after flush+drain
2. submit_store registers keys; get_finished_jobs reports success
3. submit_load writes zeros into the primary_kv_view slot
4. Multiple blocks handled correctly
5. Configured delays are applied
6. Shutdown completes cleanly
"""

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import JobMetadata
from vllm.v1.kv_offload.tiering.sim.manager import SimulatedTierManager

_CTX = ReqContext(req_id="test-sim")
_TPB = 16
_MOCK_SPEC = MagicMock()
_MOCK_SPEC.tokens_per_block = (_TPB,)
_NUM_BLOCKS = 8
_BLOCK_BYTES = 64


def _make_primary_view(
    num_blocks: int = _NUM_BLOCKS, block_bytes: int = _BLOCK_BYTES
) -> memoryview:
    arr = np.zeros((num_blocks, block_bytes), dtype=np.int8)
    return memoryview(arr)


def _make_tier(
    primary_view: memoryview | None = None,
    lookup_delay_ms: float = 0.0,
    n_read_threads: int = 2,
    n_write_threads: int = 2,
) -> SimulatedTierManager:
    if primary_view is None:
        primary_view = _make_primary_view()
    return SimulatedTierManager(
        offloading_spec=_MOCK_SPEC,
        primary_kv_view=primary_view,
        tier_type="sim",
        lookup_delay_ms=lookup_delay_ms,
        n_read_threads=n_read_threads,
        n_write_threads=n_write_threads,
    )


def _to_key(i: int) -> bytes:
    return make_offload_key(str(i).encode(), 0)


def _make_job(
    job_id: int, block_ids: list[int], req_context: ReqContext = _CTX
) -> JobMetadata:
    return JobMetadata(
        job_id=job_id,
        keys=[_to_key(bid) for bid in block_ids],
        block_ids=np.array(block_ids, dtype=np.int64),
        is_promotion=False,
        req_context=req_context,
    )


def _flush(tier: SimulatedTierManager) -> None:
    tier.on_schedule_end(ScheduleEndContext(new_req_ids=[], preempted_req_ids=()))


def _resolve_lookup(
    tier: SimulatedTierManager, key, max_wait_s: float = 2.0
) -> LookupResult:
    """Poll until lookup resolves past RETRY, or timeout.

    flush() is called on every iteration because _need_to_drain is reset
    to False after drain_results() runs, even when results aren't available
    yet — subsequent lookup() calls would skip draining without it.
    """
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        _flush(tier)
        result = tier.lookup(key, _CTX)
        if result is not LookupResult.RETRY:
            return result
        time.sleep(0.01)
    raise TimeoutError(f"lookup did not resolve within {max_wait_s}s")


@pytest.fixture
def tier():
    t = _make_tier()
    yield t
    t.shutdown()


class TestLookup:
    def test_first_lookup_returns_retry(self, tier):
        assert tier.lookup(_to_key(1), _CTX) is LookupResult.RETRY

    def test_unknown_key_resolves_to_miss(self, tier):
        key = _to_key(99)
        tier.lookup(key, _CTX)
        assert _resolve_lookup(tier, key) is LookupResult.MISS

    def test_stored_key_resolves_to_hit(self, tier):
        key = _to_key(1)
        tier.submit_store(_make_job(0, [1]))
        tier.drain_jobs()

        tier.lookup(key, _CTX)
        assert _resolve_lookup(tier, key) is LookupResult.HIT

    def test_unstored_key_is_miss_after_store_of_other(self, tier):
        tier.submit_store(_make_job(0, [1]))
        tier.drain_jobs()

        key_missing = _to_key(2)
        tier.lookup(key_missing, _CTX)
        assert _resolve_lookup(tier, key_missing) is LookupResult.MISS

    def test_multiple_keys_resolve_correctly(self, tier):
        tier.submit_store(_make_job(0, [0, 1, 2]))
        tier.drain_jobs()

        for i in range(5):
            tier.lookup(_to_key(i), _CTX)
        _flush(tier)
        time.sleep(0.05)

        for i in range(3):
            assert tier.lookup(_to_key(i), _CTX) is LookupResult.HIT
        for i in range(3, 5):
            assert tier.lookup(_to_key(i), _CTX) is LookupResult.MISS


class TestStore:
    def test_store_completes_successfully(self, tier):
        tier.submit_store(_make_job(42, [0, 1, 2]))
        tier.drain_jobs()
        results = list(tier.get_finished_jobs())
        assert len(results) == 1
        assert results[0].job_id == 42
        assert results[0].success is True

    def test_multiple_store_jobs(self, tier):
        for job_id in range(4):
            tier.submit_store(_make_job(job_id, [job_id]))
        tier.drain_jobs()
        results = {r.job_id: r for r in tier.get_finished_jobs()}
        assert len(results) == 4
        assert all(r.success for r in results.values())

    def test_store_registers_all_keys(self, tier):
        block_ids = [0, 1, 2, 3]
        tier.submit_store(_make_job(0, block_ids))
        tier.drain_jobs()

        for bid in block_ids:
            tier.lookup(_to_key(bid), _CTX)
        _flush(tier)
        time.sleep(0.05)

        for bid in block_ids:
            assert tier.lookup(_to_key(bid), _CTX) is LookupResult.HIT


class TestLoad:
    def test_load_writes_zeros_to_primary(self):
        arr = np.zeros((_NUM_BLOCKS, _BLOCK_BYTES), dtype=np.int8)
        view = memoryview(arr)
        t = _make_tier(primary_view=view)
        try:
            arr[3, :] = 0x7F

            t.submit_store(_make_job(0, [3]))
            t.drain_jobs()
            list(t.get_finished_jobs())

            t.submit_load(_make_job(1, [3]))
            t.drain_jobs()
            list(t.get_finished_jobs())

            assert np.all(arr[3, :] == 0)
        finally:
            t.shutdown()

    def test_load_completes_with_success(self, tier):
        tier.submit_store(_make_job(0, [0]))
        tier.drain_jobs()
        list(tier.get_finished_jobs())

        tier.submit_load(_make_job(1, [0]))
        tier.drain_jobs()
        results = list(tier.get_finished_jobs())
        assert len(results) == 1
        assert results[0].job_id == 1
        assert results[0].success is True

    def test_multiple_load_jobs(self, tier):
        for i in range(4):
            tier.submit_store(_make_job(i, [i]))
        tier.drain_jobs()
        list(tier.get_finished_jobs())

        for i in range(4):
            tier.submit_load(_make_job(10 + i, [i]))
        tier.drain_jobs()
        results = {r.job_id: r for r in tier.get_finished_jobs()}
        assert len(results) == 4
        assert all(r.success for r in results.values())


class TestDelays:
    def test_write_overhead_is_applied(self):
        overhead_ms = 50
        t = SimulatedTierManager(
            offloading_spec=_MOCK_SPEC,
            primary_kv_view=_make_primary_view(),
            tier_type="sim",
            write_overhead_ms=overhead_ms,
            n_read_threads=2,
            n_write_threads=2,
        )
        try:
            start = time.monotonic()
            t.submit_store(_make_job(0, [0]))
            t.drain_jobs()
            elapsed_ms = (time.monotonic() - start) * 1000
            assert elapsed_ms >= overhead_ms * 0.9
        finally:
            t.shutdown()

    def test_read_overhead_is_applied(self):
        overhead_ms = 50
        t = SimulatedTierManager(
            offloading_spec=_MOCK_SPEC,
            primary_kv_view=_make_primary_view(),
            tier_type="sim",
            read_overhead_ms=overhead_ms,
            n_read_threads=2,
            n_write_threads=2,
        )
        try:
            t.submit_store(_make_job(0, [0]))
            t.drain_jobs()
            list(t.get_finished_jobs())

            start = time.monotonic()
            t.submit_load(_make_job(1, [0]))
            t.drain_jobs()
            elapsed_ms = (time.monotonic() - start) * 1000
            assert elapsed_ms >= overhead_ms * 0.9
        finally:
            t.shutdown()


class TestQueueBalancing:
    def _make_balancing_tier(
        self,
        enable: bool = True,
        prefill_ratio: float = 1.0,
        interval_s: float = 3600.0,
        alpha: float = 1.0,
    ) -> SimulatedTierManager:
        return SimulatedTierManager(
            offloading_spec=_MOCK_SPEC,
            primary_kv_view=_make_primary_view(),
            tier_type="sim",
            n_read_threads=2,
            n_write_threads=2,
            enable_queue_balancing=enable,
            ratio_init=prefill_ratio,
            ratio_update_interval_s=interval_s,
            ratio_smoothing_alpha=alpha,
        )

    @staticmethod
    def _lookup(
        tier: SimulatedTierManager, req_id: str, block_ids: list[int]
    ) -> list[bool]:
        keys = [_to_key(i) for i in block_ids]
        return list(tier._lookup_manager.batch_lookup(keys, ReqContext(req_id)))

    @staticmethod
    def _prefill_done(tier: SimulatedTierManager, *req_ids: str) -> None:
        tier.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=(), prefill_done_req_ids=req_ids
            )
        )

    def test_ratio_split_routes_and_is_sticky(self):
        # ratio=1 -> every second routed request is forced to prefill.
        t = self._make_balancing_tier(prefill_ratio=1.0)
        try:
            t._stored_keys = {_to_key(i) for i in range(4)}
            assert self._lookup(t, "r1", [0, 1, 2, 3]) == [True] * 4
            assert self._lookup(t, "r2", [0, 1, 2, 3]) == [False] * 4
            assert self._lookup(t, "r1", [0, 1, 2, 3]) == [True] * 4
            assert self._lookup(t, "r2", [0, 1, 2, 3]) == [False] * 4
            assert t._queue_tokens == {"prefill": 4 * _TPB, "load": 4 * _TPB}
            assert t._forced_prefill_blocks == 4
            assert t._routed_since_update == 2
        finally:
            t.shutdown()

    def test_pure_miss_enters_prefill_queue(self):
        t = self._make_balancing_tier()
        try:
            assert self._lookup(t, "m", [0, 1]) == [False, False]
            assert t._req_path["m"] == "prefill"
            assert t._queue_tokens["prefill"] == 2 * _TPB
            # Pure misses are not routing decisions, so they can't trigger nudges.
            assert t._routed_since_update == 0
        finally:
            t.shutdown()

    def test_tokens_ahead_counts_outstanding_requests(self):
        t = self._make_balancing_tier()
        try:
            self._lookup(t, "a", [0, 1])
            self._lookup(t, "b", [2, 3, 4])
            entry = t._req_queue["b"]
            assert entry.tokens_ahead == 2 * _TPB
            assert entry.own_tokens == 3 * _TPB
        finally:
            t.shutdown()

    def test_prefill_progress_shrinks_tokens_ahead(self):
        # Chunks already scheduled for prefill are not ahead of a newcomer.
        t = self._make_balancing_tier()
        try:
            self._lookup(t, "a", [0, 1, 2])
            t.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[],
                    preempted_req_ids=(),
                    prefill_scheduled_tokens={"a": _TPB, "unknown": _TPB},
                )
            )
            assert t._queue_tokens["prefill"] == 2 * _TPB
            self._lookup(t, "b", [3])
            assert t._req_queue["b"].tokens_ahead == 2 * _TPB

            self._prefill_done(t, "a")
            assert t._queue_tokens["prefill"] == _TPB
        finally:
            t.shutdown()

    def test_prefill_progress_is_capped_at_own_tokens(self):
        t = self._make_balancing_tier()
        try:
            self._lookup(t, "a", [0])
            t.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[],
                    preempted_req_ids=(),
                    prefill_scheduled_tokens={"a": 10 * _TPB},
                )
            )
            assert t._queue_tokens["prefill"] == 0
            self._prefill_done(t, "a")
            assert t._queue_tokens["prefill"] == 0
        finally:
            t.shutdown()

    def test_load_progress_shrinks_tokens_ahead(self):
        t = self._make_balancing_tier(prefill_ratio=0.02)
        try:
            t._stored_keys = {_to_key(i) for i in range(3)}
            self._lookup(t, "a", [0, 1, 2])
            # One of three blocks loaded: the request is still in the load
            # queue, but only its unloaded blocks are ahead of a newcomer.
            t._load_block_tracked(
                "a",
                _to_key(0),
                t._primary_kv_view,
                0,
                t._block_size,
                t._read_limiter,
                t._stored_keys,
                t._stored_keys_lock,
            )
            assert t._req_queue["a"].done_tokens == _TPB
            assert t._queue_tokens["load"] == 2 * _TPB
            self._lookup(t, "b", [0])
            assert t._req_queue["b"].tokens_ahead == 2 * _TPB
        finally:
            t.shutdown()

    def test_load_done_records_speed_and_enqueues_tail(self):
        t = self._make_balancing_tier(prefill_ratio=0.02)
        try:
            t._stored_keys = {_to_key(i) for i in range(2)}
            assert self._lookup(t, "l", [0, 1, 2]) == [True, True, False]
            assert t._queue_tokens["load"] == 2 * _TPB

            t.submit_load(_make_job(7, [0, 1], ReqContext("l")))
            t.drain_jobs()
            list(t.get_finished_jobs())

            assert len(t._speeds["load"]) == 1
            assert t._queue_tokens["load"] == 0
            tail = t._req_queue["l"]
            assert tail.path == "prefill"
            assert tail.own_tokens == _TPB

            self._prefill_done(t, "l")
            assert len(t._speeds["prefill"]) == 1
            assert t._queue_tokens["prefill"] == 0
        finally:
            t.shutdown()

    def test_prefill_done_records_speed(self):
        t = self._make_balancing_tier()
        try:
            self._lookup(t, "p", [0, 1])
            time.sleep(0.01)
            self._prefill_done(t, "p")
            assert "p" not in t._req_queue
            [(speed, ahead)] = list(t._speeds["prefill"])
            assert ahead == 0
            assert 0 < speed <= 2 * _TPB / 0.01
        finally:
            t.shutdown()

    def test_request_finished_records_prefill_but_drops_load(self):
        t = self._make_balancing_tier(prefill_ratio=0.02)
        try:
            t._stored_keys = {_to_key(0)}
            self._lookup(t, "p", [5])
            self._lookup(t, "l", [0])
            t.on_request_finished(ReqContext("p"))
            t.on_request_finished(ReqContext("l"))
            assert len(t._speeds["prefill"]) == 1
            assert len(t._speeds["load"]) == 0
            assert t._queue_tokens == {"prefill": 0, "load": 0}
            assert not t._req_queue and not t._req_path
        finally:
            t.shutdown()

    def _seed(self, t, prefill: list[float], load: list[float], routed: int = 1):
        t._speeds["prefill"].extend((s, 0) for s in prefill)
        t._speeds["load"].extend((s, 0) for s in load)
        t._new_samples = {"prefill": len(prefill), "load": len(load)}
        t._routed_since_update = routed

    def test_update_sets_ratio_to_speed_ratio(self):
        t = self._make_balancing_tier(interval_s=0.0)
        try:
            self._seed(t, prefill=[100.0, 300.0], load=[50.0])
            t._maybe_update_ratio()
            assert t._prefill_ratio == pytest.approx(4.0)
            assert t._new_samples == {"prefill": 0, "load": 0}
        finally:
            t.shutdown()

    def test_update_smooths_ratio_in_log_space(self):
        # alpha=0.5 from ratio 1 toward measured 4 -> geometric mean 2.
        t = self._make_balancing_tier(interval_s=0.0, alpha=0.5)
        try:
            self._seed(t, prefill=[200.0], load=[50.0])
            t._maybe_update_ratio()
            assert t._prefill_ratio == pytest.approx(2.0)
        finally:
            t.shutdown()

    def test_update_clamps_ratio(self):
        t = self._make_balancing_tier(interval_s=0.0)
        try:
            self._seed(t, prefill=[1e6], load=[1.0])
            t._maybe_update_ratio()
            assert t._prefill_ratio == 50.0
        finally:
            t.shutdown()

    @pytest.mark.parametrize(
        "prefill,load,expected",
        [([10.0], [], 1.0 / 1.25), ([], [10.0], 1.25)],
        ids=["load_empty", "prefill_empty"],
    )
    def test_update_nudges_toward_empty_queue(self, prefill, load, expected):
        t = self._make_balancing_tier(interval_s=0.0)
        try:
            self._seed(t, prefill=prefill, load=load)
            t._maybe_update_ratio()
            assert t._prefill_ratio == pytest.approx(expected)
        finally:
            t.shutdown()

    def test_update_holds_without_routed_hits_or_samples(self):
        # Warmup: only pure misses, so routing has no effect -> no nudge.
        t = self._make_balancing_tier(interval_s=0.0)
        try:
            self._seed(t, prefill=[10.0], load=[], routed=0)
            t._maybe_update_ratio()
            assert t._prefill_ratio == 1.0
            self._seed(t, prefill=[], load=[], routed=3)
            t._maybe_update_ratio()
            assert t._prefill_ratio == 1.0
        finally:
            t.shutdown()

    def test_disabled_queue_balancing(self):
        t = self._make_balancing_tier(enable=False)
        try:
            t._stored_keys = {_to_key(i) for i in range(4)}
            assert self._lookup(t, "d", [0, 1, 2, 3]) == [True] * 4
            assert not t._req_queue
        finally:
            t.shutdown()


class TestShutdown:
    def test_shutdown_after_store(self):
        t = _make_tier()
        t.submit_store(_make_job(0, [0, 1, 2]))
        t.drain_jobs()
        t.shutdown()

    def test_shutdown_idle(self):
        t = _make_tier()
        t.shutdown()
