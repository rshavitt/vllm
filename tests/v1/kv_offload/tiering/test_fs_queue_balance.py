# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for QueueBalancer (fs-tier queue balancing between load/prefill)."""

import time

import pytest

from vllm.v1.kv_offload.base import ScheduleEndContext
from vllm.v1.kv_offload.tiering.fs.queue_balance import (
    PATH_LOAD,
    PATH_PREFILL,
    QueueBalancer,
)

_TPK = 16


def _make(ratio: float = 1.0, interval_s: float = 3600.0, alpha: float = 1.0):
    return QueueBalancer(
        tokens_per_key=_TPK,
        ratio_init=ratio,
        update_interval_s=interval_s,
        alpha=alpha,
    )


def _ctx(progress=None, done=()) -> ScheduleEndContext:
    return ScheduleEndContext(
        new_req_ids=[],
        preempted_req_ids=(),
        prefill_done_req_ids=done,
        prefill_scheduled_tokens=progress,
    )


def _seed(b: QueueBalancer, prefill: list[float], load: list[float], routed=1):
    b._speeds[PATH_PREFILL].extend((s, 0) for s in prefill)
    b._speeds[PATH_LOAD].extend((s, 0) for s in load)
    b._new_samples = {PATH_PREFILL: len(prefill), PATH_LOAD: len(load)}
    b._routed_since_update = routed


class TestRouting:
    def test_ratio_split_routes_and_is_sticky(self):
        # ratio=1 -> every second routed request is forced to prefill.
        b = _make(ratio=1.0)
        hits = [True] * 4
        assert b.filter_lookup("r1", hits) == hits
        assert b.filter_lookup("r2", hits) == [False] * 4
        assert b.filter_lookup("r1", hits) == hits
        assert b.filter_lookup("r2", hits) == [False] * 4
        assert b._queue_tokens == {PATH_PREFILL: 4 * _TPK, PATH_LOAD: 4 * _TPK}
        assert b._forced_prefill_keys == 4
        assert b._routed_since_update == 2

    def test_pure_miss_enters_prefill_queue(self):
        b = _make()
        assert b.filter_lookup("m", [False, False]) == [False, False]
        assert b._req_path["m"] == PATH_PREFILL
        assert b._queue_tokens[PATH_PREFILL] == 2 * _TPK
        # Pure misses are not routing decisions, so they can't trigger nudges.
        assert b._routed_since_update == 0

    def test_tokens_ahead_counts_outstanding_requests(self):
        b = _make()
        b.filter_lookup("a", [False] * 2)
        b.filter_lookup("b", [False] * 3)
        entry = b._req_queue["b"]
        assert entry.tokens_ahead == 2 * _TPK
        assert entry.own_tokens == 3 * _TPK


class TestProgressAndFinish:
    def test_prefill_progress_shrinks_tokens_ahead(self):
        # Chunks already scheduled for prefill are not ahead of a newcomer.
        b = _make()
        b.filter_lookup("a", [False] * 3)
        b.on_schedule_end(_ctx(progress={"a": _TPK, "unknown": _TPK}))
        assert b._queue_tokens[PATH_PREFILL] == 2 * _TPK
        b.filter_lookup("b", [False])
        assert b._req_queue["b"].tokens_ahead == 2 * _TPK

        b.on_schedule_end(_ctx(done=["a"]))
        assert b._queue_tokens[PATH_PREFILL] == _TPK

    def test_prefill_progress_is_capped_at_own_tokens(self):
        b = _make()
        b.filter_lookup("a", [False])
        b.on_schedule_end(_ctx(progress={"a": 10 * _TPK}))
        assert b._queue_tokens[PATH_PREFILL] == 0
        b.on_schedule_end(_ctx(done=["a"]))
        assert b._queue_tokens[PATH_PREFILL] == 0

    def test_prefill_done_records_speed(self):
        b = _make()
        b.filter_lookup("p", [False] * 2)
        time.sleep(0.01)
        b.on_schedule_end(_ctx(done=["p"]))
        assert "p" not in b._req_queue
        [(speed, ahead)] = list(b._speeds[PATH_PREFILL])
        assert ahead == 0
        assert 0 < speed <= 2 * _TPK / 0.01

    def test_load_done_records_speed_and_enqueues_tail(self):
        b = _make(ratio=0.02)
        assert b.filter_lookup("l", [True, True, False]) == [True, True, False]
        assert b._queue_tokens[PATH_LOAD] == 2 * _TPK

        b.on_load_submitted(7, "l")
        b.on_load_submitted(8, "l")
        b.on_load_job_finished(7, success=True)
        # Still one pending load job: the request stays in the load queue.
        assert b._req_queue["l"].path == PATH_LOAD

        b.on_load_job_finished(8, success=True)
        assert len(b._speeds[PATH_LOAD]) == 1
        assert b._queue_tokens[PATH_LOAD] == 0
        tail = b._req_queue["l"]
        assert tail.path == PATH_PREFILL
        assert tail.own_tokens == _TPK

        b.on_schedule_end(_ctx(done=["l"]))
        assert len(b._speeds[PATH_PREFILL]) == 1
        assert b._queue_tokens[PATH_PREFILL] == 0

    def test_failed_load_records_no_speed(self):
        b = _make(ratio=0.02)
        b.filter_lookup("l", [True])
        b.on_load_submitted(1, "l")
        b.on_load_job_finished(1, success=False)
        assert len(b._speeds[PATH_LOAD]) == 0
        assert b._queue_tokens[PATH_LOAD] == 0

    def test_request_finished_records_prefill_but_drops_load(self):
        b = _make(ratio=0.02)
        b.filter_lookup("p", [False])
        b.filter_lookup("l", [True])
        b.on_request_finished("p")
        b.on_request_finished("l")
        assert len(b._speeds[PATH_PREFILL]) == 1
        assert len(b._speeds[PATH_LOAD]) == 0
        assert b._queue_tokens == {PATH_PREFILL: 0, PATH_LOAD: 0}
        assert not b._req_queue and not b._req_path


class TestRatioUpdate:
    def test_sets_ratio_to_speed_ratio(self):
        b = _make(interval_s=0.0)
        _seed(b, prefill=[100.0, 300.0], load=[50.0])
        b.maybe_update_ratio()
        assert b.ratio == pytest.approx(4.0)
        assert b._new_samples == {PATH_PREFILL: 0, PATH_LOAD: 0}

    def test_smooths_ratio_in_log_space(self):
        # alpha=0.5 from ratio 1 toward measured 4 -> geometric mean 2.
        b = _make(interval_s=0.0, alpha=0.5)
        _seed(b, prefill=[200.0], load=[50.0])
        b.maybe_update_ratio()
        assert b.ratio == pytest.approx(2.0)

    def test_clamps_ratio(self):
        b = _make(interval_s=0.0)
        _seed(b, prefill=[1e6], load=[1.0])
        b.maybe_update_ratio()
        assert b.ratio == 50.0

    @pytest.mark.parametrize(
        "prefill,load,expected",
        [([10.0], [], 1.0 / 1.25), ([], [10.0], 1.25)],
        ids=["load_empty", "prefill_empty"],
    )
    def test_nudges_toward_empty_queue(self, prefill, load, expected):
        b = _make(interval_s=0.0)
        _seed(b, prefill=prefill, load=load)
        b.maybe_update_ratio()
        assert b.ratio == pytest.approx(expected)

    def test_holds_without_routed_hits_or_samples(self):
        # Warmup: only pure misses, so routing has no effect -> no nudge.
        b = _make(interval_s=0.0)
        _seed(b, prefill=[10.0], load=[], routed=0)
        b.maybe_update_ratio()
        assert b.ratio == 1.0
        _seed(b, prefill=[], load=[], routed=3)
        b.maybe_update_ratio()
        assert b.ratio == 1.0

    def test_respects_update_interval(self):
        b = _make(interval_s=3600.0)
        _seed(b, prefill=[200.0], load=[50.0])
        b.maybe_update_ratio()
        assert b.ratio == 1.0
