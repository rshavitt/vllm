# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive prefill/load routing for the filesystem tier (queue balance v8.1).

Each request is routed once, at its first lookup, to either the load path
(use the blocks stored in the tier) or the prefill path (ignore them and
recompute). The share of requests sent to prefill is ratio / (1 + ratio).

The ratio is tuned by hill climbing on J, the mean finish time of the requests
that finished in the current window. A request's finish time is measured from
the moment it was routed until the request finished. Requests with no stored
blocks are on the prefill path.
"""

import threading
import time
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

RATIO_STEP = 1.25
RATIO_MIN = 0.02
RATIO_MAX = 50.0

PATH_PREFILL = "prefill"
PATH_LOAD = "load"


@dataclass(slots=True)
class _Route:
    path: str
    decided_at: float
    forced: bool


class QueueBalancer:
    """Thread-safe router and ratio tuner.

    route() is called from the lookup thread; on_request_finished() and
    maybe_update_ratio() from the scheduler thread.

    Args:
        ratio_init: Initial prefill:load odds.
        update_interval_s: Minimum time between ratio updates.
        min_samples: Minimum finished requests in a window to update.
        ratio_step: Multiplicative ratio change per update (> 1).

    """

    def __init__(
        self,
        ratio_init: float = 1.0,
        update_interval_s: float = 1.0,
        min_samples: int = 20,
        ratio_step: float = RATIO_STEP,
    ) -> None:
        if ratio_step <= 1.0:
            raise ValueError(f"ratio_step must be > 1, got {ratio_step}")
        self.ratio = min(max(float(ratio_init), RATIO_MIN), RATIO_MAX)
        self._step = float(ratio_step)
        self._update_interval_s = update_interval_s
        self._min_samples = min_samples
        self._lock = threading.Lock()
        self._routes: dict[str, _Route] = {}
        self._route_credit = 0.0
        self._window: dict[str, list[float]] = {PATH_PREFILL: [], PATH_LOAD: []}
        self._j_prev: float | None = None
        self._climb_dir = 1
        self._last_update = time.monotonic()

    def route(self, req_id: str, stored_blocks: int) -> bool:
        """Route a request on its first lookup.

        Args:
            req_id: Request id.
            stored_blocks: Number of looked-up blocks present in the tier.

        Returns:
            True if the request's stored blocks must be reported as missing.

        """
        with self._lock:
            prior = self._routes.get(req_id)
            if prior is not None:
                return prior.forced
            now = time.monotonic()
            if stored_blocks == 0:
                self._routes[req_id] = _Route(PATH_PREFILL, now, forced=False)
                return False
            self._route_credit += self.ratio / (1.0 + self.ratio)
            forced = self._route_credit >= 1.0
            if forced:
                self._route_credit -= 1.0
            path = PATH_PREFILL if forced else PATH_LOAD
            self._routes[req_id] = _Route(path, now, forced)
            return forced

    def on_request_finished(self, req_id: str) -> None:
        with self._lock:
            route = self._routes.pop(req_id, None)
            if route is not None:
                self._window[route.path].append(time.monotonic() - route.decided_at)

    def maybe_update_ratio(self) -> None:
        now = time.monotonic()
        if now - self._last_update < self._update_interval_s:
            return
        with self._lock:
            lat_p = self._window[PATH_PREFILL]
            lat_l = self._window[PATH_LOAD]
            n = len(lat_p) + len(lat_l)
            if n < self._min_samples:
                return
            self._last_update = now
            j = (sum(lat_p) + sum(lat_l)) / n
            t_prefill = sum(lat_p) / len(lat_p) if lat_p else 0.0
            t_load = sum(lat_l) / len(lat_l) if lat_l else 0.0

            j_prev = self._j_prev
            if j_prev is None:
                # First move: head toward the path that finishes faster.
                self._climb_dir = -1 if lat_p and lat_l and t_load < t_prefill else 1
            elif j > j_prev:
                self._climb_dir = -self._climb_dir
            self._j_prev = j

            old = self.ratio
            new = old * self._step**self._climb_dir
            self.ratio = min(max(new, RATIO_MIN), RATIO_MAX)
            self._window = {PATH_PREFILL: [], PATH_LOAD: []}

        logger.info(
            "Adaptive ratio: %.2f -> %.2f (T_prefill=%.3fs, T_load=%.3fs, "
            "J=%.3fs, J_prev=%s, dir=%+d, step=%.2f, n=%d, n_prefill=%d, n_load=%d)",
            old,
            self.ratio,
            t_prefill,
            t_load,
            j,
            f"{j_prev:.3f}" if j_prev is not None else "none",
            self._climb_dir,
            self._step,
            n,
            len(lat_p),
            len(lat_l),
        )
