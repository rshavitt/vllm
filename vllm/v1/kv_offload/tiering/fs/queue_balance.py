# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queue balancing (v10) between loading from storage and recomputing.

The ratio is the prefill:load split of routed requests (odds), so the prefill
fraction is ratio / (1 + ratio): [0.02, 50] -> ~2% .. ~98% prefill. Each
request is timed from its routing decision until its own work (load or
prefill, no decode) is done; its queue speed is
(unprocessed tokens ahead of it in the queue + its own tokens) / elapsed.
Prefill progress is tracked per scheduled chunk; load progress is credited
when the request's load completes. Every update interval the ratio moves
toward mean(prefill speed) / mean(load speed) over the last window_size
requests of each queue, smoothed in log space by alpha (1 = jump to the
measured ratio). If a queue got no new samples while hit requests were being
routed, the ratio is nudged toward it by _NUDGE so it gets traffic again.
"""

import threading
import time
from collections import deque
from collections.abc import Collection
from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import ScheduleEndContext

logger = init_logger(__name__)

_NUDGE = 1.25
_RATIO_MIN = 0.02
_RATIO_MAX = 50.0

PATH_PREFILL = "prefill"
PATH_LOAD = "load"


@dataclass
class _QueueEntry:
    path: str
    # time.monotonic() when the request entered the queue.
    start: float
    tokens_ahead: int
    own_tokens: int
    # Load path only: missed keys prefilled after the load completes.
    tail_keys: int = 0
    # Own tokens already processed.
    done_tokens: int = 0


class QueueBalancer:
    """Routes storage-hit requests to load or prefill by measured queue speed.

    Thread-safe: filter_lookup() runs on the async-lookup thread, everything
    else on the scheduler thread.
    """

    def __init__(
        self,
        tokens_per_key: int,
        ratio_init: float = 1.0,
        update_interval_s: float = 1.0,
        window_size: int = 20,
        alpha: float = 0.75,
        stats_log_interval: int = 100,
    ) -> None:
        assert 0.0 < alpha <= 1.0, "ratio_smoothing_alpha must be in (0, 1]"
        self._tokens_per_key = tokens_per_key
        self.ratio = float(ratio_init)
        self._update_interval_s = update_interval_s
        self._alpha = float(alpha)
        self._lock = threading.Lock()

        # req_id -> path chosen at the routing decision (sticky).
        self._req_path: dict[str, str] = {}
        # Requests currently waiting in / being processed by a queue.
        self._req_queue: dict[str, _QueueEntry] = {}
        # Unprocessed tokens of all requests currently in each queue.
        self._queue_tokens: dict[str, int] = {PATH_PREFILL: 0, PATH_LOAD: 0}
        # Last window_size (speed tok/s, tokens_ahead) samples per queue.
        self._speeds: dict[str, deque[tuple[float, int]]] = {
            PATH_PREFILL: deque(maxlen=window_size),
            PATH_LOAD: deque(maxlen=window_size),
        }
        self._new_samples: dict[str, int] = {PATH_PREFILL: 0, PATH_LOAD: 0}
        # Requests with storage hits routed since the last ratio update.
        self._routed_since_update: int = 0
        self._last_update: float = time.monotonic()
        # Credit accumulator for the deterministic prefill/load split.
        self._route_credit: float = 0.0

        self._load_job_req: dict[int, str] = {}
        self._req_pending_load_jobs: dict[str, int] = {}

        self._total_lookup_keys: int = 0
        self._storage_hit_keys: int = 0
        self._forced_prefill_keys: int = 0
        self._lookup_call_count: int = 0
        self._stats_log_interval = stats_log_interval

    def filter_lookup(self, req_id: str, hits: list[bool]) -> list[bool]:
        """Route a request on its first lookup; return the hits to report."""
        stored_count = sum(hits)
        num_keys = len(hits)
        with self._lock:
            self._total_lookup_keys += num_keys
            self._storage_hit_keys += stored_count
            self._lookup_call_count += 1
            if self._lookup_call_count % self._stats_log_interval == 0:
                self._log_stats_locked("Queue balancing stats")

            path = self._req_path.get(req_id)
            if path is None:
                path = self._route(req_id, num_keys, stored_count)
        if path == PATH_PREFILL:
            return [False] * num_keys
        return hits

    def on_load_submitted(self, job_id: int, req_id: str) -> None:
        self._load_job_req[job_id] = req_id
        self._req_pending_load_jobs[req_id] = (
            self._req_pending_load_jobs.get(req_id, 0) + 1
        )

    def on_load_job_finished(self, job_id: int, success: bool) -> None:
        req_id = self._load_job_req.pop(job_id, None)
        if req_id is None:
            return
        remaining = self._req_pending_load_jobs.get(req_id, 1) - 1
        if remaining > 0:
            self._req_pending_load_jobs[req_id] = remaining
            return
        self._req_pending_load_jobs.pop(req_id, None)
        with self._lock:
            entry = self._req_queue.get(req_id)
            if entry is None or entry.path != PATH_LOAD:
                return
            now = time.monotonic()
            self._finish(req_id, now, record=success)
            # The missed tail of the prompt is computed after the load.
            if entry.tail_keys > 0:
                self._enqueue(
                    req_id, PATH_PREFILL, now, entry.tail_keys * self._tokens_per_key
                )

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        progress = context.prefill_scheduled_tokens or {}
        if not progress and not context.prefill_done_req_ids:
            return
        now = time.monotonic()
        with self._lock:
            for req_id, num_tokens in progress.items():
                self._add_progress(req_id, PATH_PREFILL, num_tokens)
            self._finish_prefills(context.prefill_done_req_ids, now)

    def on_request_finished(self, req_id: str) -> None:
        self._req_pending_load_jobs.pop(req_id, None)
        with self._lock:
            self._req_path.pop(req_id, None)
            entry = self._req_queue.get(req_id)
            if entry is not None:
                # A prefill still queued finished without a later step (e.g.
                # one output token); a load still queued never completed.
                self._finish(
                    req_id, time.monotonic(), record=entry.path == PATH_PREFILL
                )

    def maybe_update_ratio(self) -> None:
        now = time.monotonic()
        if now - self._last_update < self._update_interval_s:
            return

        with self._lock:
            self._last_update = now
            sp = self._speeds[PATH_PREFILL]
            sl = self._speeds[PATH_LOAD]
            new_p = self._new_samples[PATH_PREFILL]
            new_l = self._new_samples[PATH_LOAD]
            routed = self._routed_since_update
            v_prefill = sum(s for s, _ in sp) / len(sp) if sp else 0.0
            v_load = sum(s for s, _ in sl) / len(sl) if sl else 0.0
            ahead_p = sum(a for _, a in sp) / len(sp) if sp else 0.0
            ahead_l = sum(a for _, a in sl) / len(sl) if sl else 0.0

            old = self.ratio
            if new_p and new_l:
                action = "speed"
                # Geometric smoothing: log-ratio is an EMA of the measured one.
                alpha = self._alpha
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
            self.ratio = min(max(ratio, _RATIO_MIN), _RATIO_MAX)

            self._new_samples = {PATH_PREFILL: 0, PATH_LOAD: 0}
            self._routed_since_update = 0
            q_prefill = self._queue_tokens[PATH_PREFILL]
            q_load = self._queue_tokens[PATH_LOAD]

        logger.info(
            "Adaptive ratio: %.2f -> %.2f (%s, V_prefill=%.1f tok/s, "
            "V_load=%.1f tok/s, n_prefill=%d (+%d), n_load=%d (+%d), "
            "ahead_prefill=%.0f tok, ahead_load=%.0f tok, routed=%d, "
            "prefill_q=%d tok, load_q=%d tok, prefill_fraction=%.3f)",
            old,
            self.ratio,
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
            self.ratio / (1.0 + self.ratio),
        )

    def log_stats(self, prefix: str) -> None:
        with self._lock:
            self._log_stats_locked(prefix)

    def _log_stats_locked(self, prefix: str) -> None:
        total = self._total_lookup_keys
        hits = self._storage_hit_keys
        forced = self._forced_prefill_keys
        logger.info(
            "%s: total_lookups=%d, storage_hits=%d (%.1f%%), "
            "forced_prefill=%d (%.1f%%), prefill_ratio=%.2f",
            prefix,
            total,
            hits,
            100.0 * hits / total if total else 0.0,
            forced,
            100.0 * forced / total if total else 0.0,
            self.ratio,
        )

    # The methods below require self._lock to be held.

    def _route(self, req_id: str, num_keys: int, stored_count: int) -> str:
        if stored_count == 0:
            path = PATH_PREFILL
        else:
            # Deterministic split: send ratio/(1+ratio) of routed requests
            # to prefill via a credit accumulator.
            self._routed_since_update += 1
            self._route_credit += self.ratio / (1.0 + self.ratio)
            if self._route_credit >= 1.0:
                self._route_credit -= 1.0
                path = PATH_PREFILL
                self._forced_prefill_keys += stored_count
                logger.info(
                    "Queue balancing: forcing prefill for req %s (%d keys). "
                    "ratio=%.2f, prefill_q=%d tok, load_q=%d tok",
                    req_id,
                    num_keys,
                    self.ratio,
                    self._queue_tokens[PATH_PREFILL],
                    self._queue_tokens[PATH_LOAD],
                )
            else:
                path = PATH_LOAD
        self._req_path[req_id] = path
        tpk = self._tokens_per_key
        now = time.monotonic()
        if path == PATH_PREFILL:
            self._enqueue(req_id, path, now, num_keys * tpk)
        else:
            self._enqueue(
                req_id,
                path,
                now,
                stored_count * tpk,
                tail_keys=num_keys - stored_count,
            )
        return path

    def _enqueue(
        self,
        req_id: str,
        path: str,
        start: float,
        own_tokens: int,
        tail_keys: int = 0,
    ) -> None:
        self._req_queue[req_id] = _QueueEntry(
            path=path,
            start=start,
            tokens_ahead=self._queue_tokens[path],
            own_tokens=own_tokens,
            tail_keys=tail_keys,
        )
        self._queue_tokens[path] += own_tokens

    def _add_progress(self, req_id: str, path: str, num_tokens: int) -> None:
        entry = self._req_queue.get(req_id)
        if entry is None or entry.path != path:
            return
        delta = min(num_tokens, entry.own_tokens - entry.done_tokens)
        if delta > 0:
            entry.done_tokens += delta
            self._queue_tokens[path] -= delta

    def _finish_prefills(self, req_ids: Collection[str], now: float) -> None:
        for req_id in req_ids:
            entry = self._req_queue.get(req_id)
            if entry is not None and entry.path == PATH_PREFILL:
                self._finish(req_id, now, record=True)

    def _finish(self, req_id: str, now: float, record: bool) -> None:
        """Remove a request from its queue, recording its queue speed."""
        entry = self._req_queue.pop(req_id, None)
        if entry is None:
            return
        self._queue_tokens[entry.path] -= entry.own_tokens - entry.done_tokens
        elapsed = now - entry.start
        if record and elapsed > 0:
            speed = (entry.tokens_ahead + entry.own_tokens) / elapsed
            self._speeds[entry.path].append((speed, entry.tokens_ahead))
            self._new_samples[entry.path] += 1
