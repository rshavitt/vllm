# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive prefill/load routing for the filesystem tier (queue balance v8.2).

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
    L - chunks of submitted load jobs that have not completed yet (queued or
        being read by a pool thread).
    P - chunks waiting to be prefilled, reported by the connector at every
        schedule end: uncomputed tokens of waiting requests (WAITING /
        PREEMPTED, not awaiting an offload lookup) plus the tails (tokens
        after the loaded prefix) of requests that are loading.
Only the hit chunks of forced requests are counted as forced prefill.

Signal: queue drain time, measured directly (no rate estimate). Every routing
decision takes one snapshot per path of the work queued ahead of it:
    prefill: target = prefill chunks computed so far + all prefill chunks
             still to compute (P plus the unscheduled rest of running
             prefills; fractional chunks)
    load:    target = load chunks submitted so far (= completed + L)
The snapshot's sample is the time until the path's completed-chunks counter
reaches the target, i.e. how long the queue that was ahead took to drain. The
request's own chunks are not part of it. Every routing decision yields a
sample on both paths, so both means are always available.

Only snapshots routed after the last change of prefill_percent count: a
change drops the samples and the pending snapshots. Samples accumulate (they
are not cleared on a timer). At most once per update_interval_s the balancer
evaluates and logs one line:

    fewer than min_samples on either path -> keep accumulating
    |D_prefill - D_load| <= tol*D_load    -> no change, start a new sample
                                             set (pending snapshots kept)
    D_prefill < D_load                    -> prefill_percent += step
    otherwise                             -> prefill_percent -= step

clamped to [percent_min, percent_max]; a step blocked by a bound is handled
like the dead band. In the log line T_prefill / T_load are the mean drain
times D_prefill / D_load.
"""

import heapq
import itertools
import threading
import time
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
_PATHS = (PATH_PREFILL, PATH_LOAD)

# The prefill completed-chunks counter is fractional; tolerate float rounding
# when comparing it with a snapshot target.
_EPS = 1e-6


@dataclass(slots=True)
class _Route:
    forced: bool


class QueueBalancer:
    """Thread-safe router and prefill_percent tuner.

    route() is called from the lookup thread; on_load_done() from pool
    threads; on_load_submitted(), on_schedule_step(), on_request_finished()
    and maybe_update() from the scheduler thread.

    Args:
        percent_init: Initial prefill_percent.
        update_interval_s: Minimum time between two evaluations (each logs
            one line).
        min_samples: Minimum drain-time samples per path, routed since the
            last change, needed to update.
        percent_step: prefill_percent change per update, in percentage points.
        percent_min: Lower bound of prefill_percent (>= 0).
        percent_max: Upper bound of prefill_percent (<= 100).
        deadband: No update while |D_prefill - D_load| <= deadband * D_load.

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
        self._lock = threading.Lock()
        self._routes: dict[str, _Route] = {}

        # P as used by routing, integer chunks.
        self._prefill_queue = 0
        # Drain-time bookkeeping, in chunks.
        self._pending_prefill = 0.0  # all prefill work still to compute
        self._done = {PATH_PREFILL: 0.0, PATH_LOAD: 0.0}  # completed chunks
        self._load_submitted = 0  # load chunks submitted so far
        # Pending snapshots per path, min-heap of (target, seq, t0, generation).
        self._pending: dict[str, list[tuple[float, int, float, int]]] = {
            p: [] for p in _PATHS
        }
        self._seq = itertools.count()
        self._generation = 0
        self._samples: dict[str, list[float]] = {p: [] for p in _PATHS}
        self._samples_since = time.monotonic()

        # Per-evaluation counters, reset at every log line.
        self._window_forced_reqs = 0
        self._window_forced_chunks = 0
        self._window_nohit_reqs = 0
        self._window_stale_dropped = 0
        self._last_eval = time.monotonic()

    def _clamp(self, percent: float) -> float:
        return min(max(percent, self._percent_min), self._percent_max)

    # Queue and counter feeds -------------------------------------------

    def load_queue(self) -> int:
        """L: load chunks submitted but not completed."""
        with self._lock:
            return self._load_queue_locked()

    def _load_queue_locked(self) -> int:
        return max(0, self._load_submitted - int(self._done[PATH_LOAD]))

    def on_load_submitted(self, num_chunks: int) -> None:
        """A load job of num_chunks chunks was submitted."""
        with self._lock:
            self._load_submitted += num_chunks

    def on_load_done(self, num_chunks: int) -> None:
        """A load job of num_chunks chunks completed (or failed)."""
        now = time.monotonic()
        with self._lock:
            self._done[PATH_LOAD] += num_chunks
            self._pop_ready(PATH_LOAD, now)

    def on_schedule_step(
        self,
        num_waiting_chunks: int,
        num_pending_chunks: float,
        num_prefilled_chunks: float,
    ) -> None:
        """Feed one schedule step.

        Args:
            num_waiting_chunks: P, used by routing.
            num_pending_chunks: All prefill chunks still to compute after
                this step (P plus the unscheduled rest of running prefills),
                fractional. Prefill snapshot targets are taken from it.
            num_prefilled_chunks: Prefill chunks scheduled this step,
                fractional.

        """
        now = time.monotonic()
        with self._lock:
            self._prefill_queue = num_waiting_chunks
            self._pending_prefill = num_pending_chunks
            self._done[PATH_PREFILL] += num_prefilled_chunks
            self._pop_ready(PATH_PREFILL, now)

    # Snapshots ----------------------------------------------------------

    def _snapshot_locked(self, now: float) -> None:
        targets = {
            PATH_PREFILL: self._done[PATH_PREFILL] + self._pending_prefill,
            PATH_LOAD: float(self._load_submitted),
        }
        for path in _PATHS:
            heapq.heappush(
                self._pending[path],
                (targets[path], next(self._seq), now, self._generation),
            )
            self._pop_ready(path, now)

    def _pop_ready(self, path: str, now: float) -> None:
        heap = self._pending[path]
        done = self._done[path] + _EPS
        while heap and heap[0][0] <= done:
            _, _, t0, gen = heapq.heappop(heap)
            if gen == self._generation:
                self._samples[path].append(now - t0)
            else:
                self._window_stale_dropped += 1

    # Routing ------------------------------------------------------------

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
            self._snapshot_locked(time.monotonic())
            if hit_blocks == 0:
                self._routes[req_id] = _Route(forced=False)
                self._window_nohit_reqs += 1
                return False
            load_queue = self._load_queue_locked()
            prefill_queue = self._prefill_queue
            prefill_side = prefill_queue + miss_blocks
            share = prefill_side / (prefill_side + load_queue + hit_blocks)
            percent = self.prefill_percent
            forced = share * 100.0 < percent
            self._routes[req_id] = _Route(forced=forced)
            if forced:
                self._window_forced_reqs += 1
                self._window_forced_chunks += hit_blocks
        logger.debug(
            "Route %s -> %s (prefill share=%.1f%% vs prefill_percent=%.1f%%; "
            "prefill_queue=%d, miss=%d, load_queue=%d, hit=%d)",
            req_id,
            PATH_PREFILL if forced else PATH_LOAD,
            share * 100.0,
            percent,
            prefill_queue,
            miss_blocks,
            load_queue,
            hit_blocks,
        )
        return forced

    def on_request_finished(self, req_id: str) -> None:
        """Forget the request's routing decision."""
        with self._lock:
            self._routes.pop(req_id, None)

    # Tuning -------------------------------------------------------------

    def maybe_update(self) -> None:
        """Evaluate at most once per update interval and update
        prefill_percent from the drain-time samples routed since the last
        change. Logs one line per evaluation."""
        now = time.monotonic()
        if now - self._last_eval < self._update_interval_s:
            return
        with self._lock:
            self._last_eval = now
            lat_p = self._samples[PATH_PREFILL]
            lat_l = self._samples[PATH_LOAD]
            n_p, n_l = len(lat_p), len(lat_l)
            window_s = now - self._samples_since
            n_forced_reqs = self._window_forced_reqs
            n_forced_chunks = self._window_forced_chunks
            n_nohit_reqs = self._window_nohit_reqs
            self._window_forced_reqs = 0
            self._window_forced_chunks = 0
            self._window_nohit_reqs = 0
            prefill_queue = self._prefill_queue
            load_queue = self._load_queue_locked()

            t_prefill = sum(lat_p) / n_p if n_p else None
            t_load = sum(lat_l) / n_l if n_l else None
            old = self.prefill_percent
            delta = 0.0
            decided = False
            if t_prefill is None or t_load is None or min(n_p, n_l) < self._min_samples:
                reason = f"too few samples ({min(n_p, n_l)} < {self._min_samples})"
            else:
                decided = True
                if abs(t_prefill - t_load) <= self._deadband * t_load:
                    rel = (t_prefill / t_load - 1) * 100 if t_load > 0 else 0.0
                    reason = (
                        f"T_prefill within {self._deadband * 100:.1f}% of T_load "
                        f"({rel:+.1f}%)"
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

            if decided:
                # Start a new sample set.
                self._samples = {p: [] for p in _PATHS}
                self._samples_since = now
                if new != old:
                    # Snapshots routed under the old value no longer count.
                    self._generation += 1
                    for path in _PATHS:
                        self._window_stale_dropped += len(self._pending[path])
                        self._pending[path] = []
            stale_dropped = self._window_stale_dropped
            self._window_stale_dropped = 0
            generation = self._generation
            pending_p = len(self._pending[PATH_PREFILL])
            pending_l = len(self._pending[PATH_LOAD])

        logger.info(
            "Adaptive prefill_percent %s: %.1f -> %.1f (T_prefill=%s, T_load=%s, "
            "n_prefill=%d, n_load=%d, min_samples=%d, window=%.3fs, step=%.1f, "
            "forced_reqs=%d, forced_chunks=%d, nohit_reqs=%d, prefill_queue=%d, "
            "load_queue=%d, gen=%d, pending_prefill=%d, pending_load=%d, "
            "stale_dropped=%d)",
            outcome,
            old,
            new,
            f"{t_prefill:.3f}s" if t_prefill is not None else "none",
            f"{t_load:.3f}s" if t_load is not None else "none",
            n_p,
            n_l,
            self._min_samples,
            window_s,
            self._step,
            n_forced_reqs,
            n_forced_chunks,
            n_nohit_reqs,
            prefill_queue,
            load_queue,
            generation,
            pending_p,
            pending_l,
            stale_dropped,
        )
