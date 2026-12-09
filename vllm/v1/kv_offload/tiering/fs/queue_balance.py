# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive prefill/load routing for the filesystem tier (queue balance v8.1).

Each request is routed once, at its first lookup, to either the load path
(use the blocks stored in the tier) or the prefill path (ignore them and
recompute). Its looked-up blocks are split into hit (the consecutive stored
prefix, which would be loaded) and miss (the rest, which must be prefilled
either way). With P and L the prefill and load queues:

    hit == 0                                  -> prefill (not forced)
    (P + miss) / (P + miss + L + hit) < prefill_percent / 100
                                              -> prefill (forced: the hit
                                                 blocks are reported missing)
    otherwise                                 -> load

prefill_percent is the target share of all queued blocks that should be
waiting for prefill. Everything is counted in offload chunks (one chunk = one
block file per KV cache group):
    L - chunks of submitted load jobs no thread has started yet.
    P - chunks waiting to be prefilled, reported by the connector at every
        schedule end: uncomputed tokens of waiting requests (WAITING /
        PREEMPTED, not awaiting an offload lookup) plus the tails (tokens
        after the loaded prefix) of requests that are loading.
Only the hit chunks of forced requests are counted as forced prefill.

A request's time is measured from the moment it was routed until its prefill
ended (its first output token was produced), so decode time is excluded.
Only forced requests (prefill path) and load-path requests are sampled;
requests with no hit are not a routing choice and are not sampled.

Samples are collected per path in a window that is cleared every
update_interval_s, so only fresh samples are used. When a window closes with
at least min_samples samples:

    no prefill samples                 -> prefill_percent += step
    no load samples                    -> prefill_percent -= step
    |T_prefill - T_load| <= tol*T_load -> no change (dead band)
    T_prefill < T_load                 -> prefill_percent += step
    otherwise                          -> prefill_percent -= step

clamped to [percent_min, percent_max]. Each closed window logs one line
saying whether prefill_percent was updated and how, or why not.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

DEFAULT_PERCENT_INIT = 50.0
DEFAULT_PERCENT_STEP = 5.0
DEFAULT_PERCENT_MIN = 10.0
DEFAULT_PERCENT_MAX = 90.0
DEFAULT_DEADBAND = 0.05

PATH_PREFILL = "prefill"
PATH_LOAD = "load"


@dataclass(slots=True)
class _Route:
    path: str
    decided_at: float
    forced: bool
    prefill_done: bool = False

    @property
    def sampled(self) -> bool:
        # Requests with no hit always prefill; they are not a routing choice.
        return self.forced or self.path == PATH_LOAD


class QueueBalancer:
    """Thread-safe router and prefill_percent tuner.

    route() is called from the lookup thread; set_prefill_queue(),
    on_prefill_done(), on_request_finished() and maybe_update() from the
    scheduler thread.

    Args:
        percent_init: Initial prefill_percent.
        update_interval_s: Length of a sample window; prefill_percent is
            updated (or the reason it was not is logged) and the window is
            cleared once per interval.
        min_samples: Minimum samples (forced + load) in a window to update.
        percent_step: prefill_percent change per update, in percentage points.
        percent_min: Lower bound of prefill_percent (>= 0).
        percent_max: Upper bound of prefill_percent (<= 100).
        deadband: No update while |T_prefill - T_load| <= deadband * T_load.
        load_queue_fn: Returns the current load queue size in chunks.

    """

    def __init__(
        self,
        percent_init: float = DEFAULT_PERCENT_INIT,
        update_interval_s: float = 1.0,
        min_samples: int = 20,
        percent_step: float = DEFAULT_PERCENT_STEP,
        percent_min: float = DEFAULT_PERCENT_MIN,
        percent_max: float = DEFAULT_PERCENT_MAX,
        deadband: float = DEFAULT_DEADBAND,
        load_queue_fn: Callable[[], int] | None = None,
    ) -> None:
        if percent_step <= 0:
            raise ValueError(f"percent_step must be > 0, got {percent_step}")
        if not 0.0 <= percent_min <= percent_max <= 100.0:
            raise ValueError(
                "need 0 <= percent_min <= percent_max <= 100, got "
                f"{percent_min}, {percent_max}"
            )
        if deadband < 0:
            raise ValueError(f"deadband must be >= 0, got {deadband}")
        if update_interval_s < 0:
            raise ValueError(f"update_interval_s must be >= 0, got {update_interval_s}")
        if min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {min_samples}")
        self._percent_min = float(percent_min)
        self._percent_max = float(percent_max)
        self.prefill_percent = self._clamp(float(percent_init))
        self._step = float(percent_step)
        self._deadband = float(deadband)
        self._update_interval_s = update_interval_s
        self._min_samples = min_samples
        self._load_queue_fn = load_queue_fn or (lambda: 0)
        self._lock = threading.Lock()
        self._routes: dict[str, _Route] = {}
        self._prefill_queue = 0
        self._window: dict[str, list[float]] = {PATH_PREFILL: [], PATH_LOAD: []}
        self._window_forced_reqs = 0
        self._window_forced_chunks = 0
        self._window_nohit_reqs = 0
        self._window_start = time.monotonic()

    def _clamp(self, percent: float) -> float:
        return min(max(percent, self._percent_min), self._percent_max)

    def set_prefill_queue(self, num_chunks: int) -> None:
        """Set the prefill queue size in chunks."""
        with self._lock:
            self._prefill_queue = num_chunks

    def route(self, req_id: str, hit_blocks: int, miss_blocks: int) -> bool:
        """Route a request on its first lookup.

        Args:
            req_id: Request id.
            hit_blocks: Looked-up blocks that would be loaded (the stored
                consecutive prefix).
            miss_blocks: Looked-up blocks that must be prefilled anyway.

        Returns:
            True if the request's stored blocks must be reported as missing.

        """
        with self._lock:
            prior = self._routes.get(req_id)
            if prior is not None:
                return prior.forced
            now = time.monotonic()
            if hit_blocks == 0:
                self._routes[req_id] = _Route(PATH_PREFILL, now, forced=False)
                self._window_nohit_reqs += 1
                return False
            load_queue = self._load_queue_fn()
            prefill_queue = self._prefill_queue
            prefill_side = prefill_queue + miss_blocks
            share = prefill_side / (prefill_side + load_queue + hit_blocks)
            percent = self.prefill_percent
            forced = share * 100.0 < percent
            path = PATH_PREFILL if forced else PATH_LOAD
            self._routes[req_id] = _Route(path, now, forced)
            if forced:
                self._window_forced_reqs += 1
                self._window_forced_chunks += hit_blocks
        logger.debug(
            "Route %s -> %s (prefill share=%.1f%% vs prefill_percent=%.1f%%; "
            "prefill_queue=%d, miss=%d, load_queue=%d, hit=%d)",
            req_id,
            path,
            share * 100.0,
            percent,
            prefill_queue,
            miss_blocks,
            load_queue,
            hit_blocks,
        )
        return forced

    def on_prefill_done(self, req_id: str) -> None:
        """Record the request's time from routing to the end of its prefill."""
        with self._lock:
            route = self._routes.get(req_id)
            if route is None or route.prefill_done:
                return
            route.prefill_done = True
            if route.sampled:
                self._window[route.path].append(time.monotonic() - route.decided_at)

    def on_request_finished(self, req_id: str) -> None:
        """Forget the request. A request whose prefill never ended (e.g.
        aborted) contributes no sample."""
        with self._lock:
            self._routes.pop(req_id, None)

    def maybe_update(self) -> None:
        """Close the sample window once per update interval and update
        prefill_percent from it. Logs one line per closed window."""
        now = time.monotonic()
        if now - self._window_start < self._update_interval_s:
            return
        with self._lock:
            window_s = now - self._window_start
            self._window_start = now
            lat_p = self._window[PATH_PREFILL]
            lat_l = self._window[PATH_LOAD]
            n_forced_reqs = self._window_forced_reqs
            n_forced_chunks = self._window_forced_chunks
            n_nohit_reqs = self._window_nohit_reqs
            self._window = {PATH_PREFILL: [], PATH_LOAD: []}
            self._window_forced_reqs = 0
            self._window_forced_chunks = 0
            self._window_nohit_reqs = 0
            prefill_queue = self._prefill_queue

            n = len(lat_p) + len(lat_l)
            t_prefill = sum(lat_p) / len(lat_p) if lat_p else None
            t_load = sum(lat_l) / len(lat_l) if lat_l else None
            old = self.prefill_percent
            delta = 0.0
            if n < self._min_samples:
                reason = f"too few samples ({n} < {self._min_samples})"
            elif t_prefill is None:
                reason, delta = "no prefill samples -> step toward prefill", self._step
            elif t_load is None:
                reason, delta = "no load samples -> step toward load", -self._step
            elif abs(t_prefill - t_load) <= self._deadband * t_load:
                reason = (
                    f"T_prefill within {self._deadband * 100:.1f}% of T_load "
                    f"({(t_prefill / t_load - 1) * 100:+.1f}%)"
                )
            elif t_prefill < t_load:
                reason, delta = "T_prefill < T_load -> increase", self._step
            else:
                reason, delta = "T_prefill > T_load -> decrease", -self._step

            if delta == 0.0:
                outcome = f"not updated: {reason}"
            else:
                self.prefill_percent = self._clamp(old + delta)
                if self.prefill_percent == old:
                    bound = "percent_max" if delta > 0 else "percent_min"
                    outcome = f"not updated: {reason}, already at {bound}"
                else:
                    outcome = f"updated: {reason}"
            new = self.prefill_percent
        load_queue = self._load_queue_fn()

        logger.info(
            "Adaptive prefill_percent %s: %.1f -> %.1f (T_prefill=%s, T_load=%s, "
            "n_prefill=%d, n_load=%d, min_samples=%d, window=%.3fs, step=%.1f, "
            "forced_reqs=%d, forced_chunks=%d, nohit_reqs=%d, prefill_queue=%d, "
            "load_queue=%d)",
            outcome,
            old,
            new,
            f"{t_prefill:.3f}s" if t_prefill is not None else "none",
            f"{t_load:.3f}s" if t_load is not None else "none",
            len(lat_p),
            len(lat_l),
            self._min_samples,
            window_s,
            self._step,
            n_forced_reqs,
            n_forced_chunks,
            n_nohit_reqs,
            prefill_queue,
            load_queue,
        )
