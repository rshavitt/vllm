# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-tier mask: make the primary (CPU) tier staging-only, and count what
CPU hits remain.

With ``TIERING_ALWAYS_FROM_STORAGE`` on (the default, see cpu/manager.py), a
CPU chunk is freed as soon as its last reader releases it, so nothing stays
cached in CPU. The mask never delays a request: a chunk that is ready in CPU
is served. What it does:

  * Tracks where each CPU copy came from: a storage read (promotion), or a
    GPU->CPU store.
  * Drops a ready, unreferenced copy that nobody will release (a GPU store
    whose cascade was skipped, or a storage read whose reader finished and
    whose copy was already claimed), so the lookup goes to storage.
  * Shares an in-flight storage read: requests that wait on it (native
    HIT_PENDING while the read is in flight) get the copy held for them
    until each has loaded it (``TIERING_MASK_SHARE_READS``, default on).

Counter ``mask_served_chunks{source}``, per chunk loaded CPU->GPU:
  own_read        this request's own storage read.
  shared_read     another request's storage read.
  ownerless_take  a storage read whose reader finished before using it.
  store_in_flight a previous request's GPU->CPU store still in CPU (its write
                  to storage not finished yet): a true CPU hit.
  unmasked        CPU-cached data (only when the mask is off).
Plus ``mask_orphans_dropped`` and ``mask_holds_expired`` (safety nets).
"""

import os
import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu import manager as cpu_manager
from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics, TransferJob

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.base import SecondaryTierManager
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

logger = init_logger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in ("0", "false", "no", "")


# Requests that wait on an in-flight storage read of a chunk share that read.
SHARE_READS = _env_bool("TIERING_MASK_SHARE_READS", True)
# A shared copy is force-released after this long.
HOLD_MAX_S = float(os.environ.get("TIERING_MASK_HOLD_MAX_S", "60"))
# After a successful store, correct a cached "not there" lookup verdict.
CONFIRM_STORES = _env_bool("TIERING_MASK_CONFIRM_STORES", True)

SRC_OWN = "own_read"
SRC_SHARED = "shared_read"
SRC_OWNERLESS = "ownerless_take"
SRC_STORE_IN_FLIGHT = "store_in_flight"
SRC_UNMASKED = "unmasked"


def mask_enabled() -> bool:
    return cpu_manager._ALWAYS_FROM_STORAGE


@dataclass(slots=True)
class _Group:
    members: set[str]
    created: float
    req_context: ReqContext


class CPUMask:
    """Lookup bookkeeping; owned by TieringOffloadingManager."""

    def __init__(self, manager: "TieringOffloadingManager") -> None:
        self._m = manager
        # Current CPU copy came from storage: key -> request that read it.
        self._copy_reader: dict[OffloadKey, str] = {}
        # Copies from storage not yet claimed by any lookup.
        self._unclaimed: set[OffloadKey] = set()
        # Copy whose reader finished -> the request that claimed it.
        self._ownerless_taker: dict[OffloadKey, str] = {}
        # Primary->secondary store jobs in flight, per key.
        self._storing: dict[OffloadKey, int] = {}
        # Storage read in flight: key -> reading request.
        self._reader: dict[OffloadKey, str] = {}
        # Requests waiting on an in-flight read of key (shared-read mode).
        self._waiters: dict[OffloadKey, set[str]] = {}
        self._req_waiting: dict[str, set[OffloadKey]] = {}
        # Shared copies held for their members.
        self._group: dict[OffloadKey, _Group] = {}
        self._req_groups: dict[str, set[OffloadKey]] = {}
        # Source of each HIT, per request, counted when the chunk is loaded.
        self._hit_source: dict[str, dict[OffloadKey, str]] = {}

        self._num_orphans = 0
        self._num_expired = 0

    def _count(
        self, name: str, value: int | float = 1, labelvalues: tuple[str, ...] = ()
    ) -> None:
        self._m._metrics.increase_counter(name, value, labelvalues)

    def _alive(self, req_id: str) -> bool:
        state = self._m._req_state.get(req_id)
        return state is not None and not state.is_finished

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def filter_primary(
        self, key: OffloadKey, req_context: ReqContext, primary_hit: LookupResult
    ) -> LookupResult | None:
        """Decide a primary-tier result.

        Returns the final result (HIT / HIT_PENDING), or None to continue
        with the secondary tiers (a primary MISS, or a dropped orphan).
        """
        req_id = req_context.req_id
        if primary_hit is LookupResult.HIT_PENDING:
            # Native: a write into CPU (GPU store or storage read) is in
            # flight. A request waiting on another request's read joins it.
            reader = self._reader.get(key)
            if reader is not None and reader != req_id:
                waiters = self._waiters.get(key)
                if waiters is not None:
                    waiters.add(req_id)
                    self._req_waiting.setdefault(req_id, set()).add(key)
            return LookupResult.HIT_PENDING
        if primary_hit is not LookupResult.HIT:
            return None

        source = self._classify_hit(key, req_id)
        if source is None:
            return None  # orphan dropped: go to storage
        self._hit_source.setdefault(req_id, {})[key] = source
        return LookupResult.HIT

    def _classify_hit(self, key: OffloadKey, req_id: str) -> str | None:
        reader = self._copy_reader.get(key)
        if reader is not None:
            # The copy came from storage.
            if reader == req_id:
                self._unclaimed.discard(key)
                return SRC_OWN
            if self._ownerless_taker.get(key) == req_id:
                return SRC_OWNERLESS
            if key in self._group:
                return SRC_SHARED
            if key in self._unclaimed:
                self._unclaimed.discard(key)
                if self._alive(reader):
                    return SRC_SHARED
                self._ownerless_taker[key] = req_id
                return SRC_OWNERLESS
            if (
                mask_enabled()
                and not self._alive(reader)
                and not self._alive(self._ownerless_taker.get(key, ""))
                and self._drop_orphan(key)
            ):
                return None
            return SRC_SHARED

        # The copy came from a GPU->CPU store.
        if not mask_enabled():
            return SRC_UNMASKED
        if key in self._storing:
            return SRC_STORE_IN_FLIGHT
        if self._drop_orphan(key):
            return None
        # Pinned by another request that is loading it.
        return SRC_STORE_IN_FLIGHT

    def _drop_orphan(self, key: OffloadKey) -> bool:
        """Remove a ready, unreferenced chunk nobody will release. True if removed."""
        primary = self._m.primary_tier
        chunk = primary._policy.get(key)
        if chunk is None or not chunk.is_ready or chunk.ref_cnt != 0:
            return False
        primary._policy.remove(key)
        primary._free_chunk(chunk)
        primary._num_evictable_cache_chunks -= 1
        assert primary._num_evictable_cache_chunks >= 0
        self._forget_copy(key)
        self._num_orphans += 1
        self._count(TieringOffloadingMetrics.MASK_ORPHANS_DROPPED)
        return True

    def _forget_copy(self, key: OffloadKey) -> None:
        self._copy_reader.pop(key, None)
        self._unclaimed.discard(key)
        self._ownerless_taker.pop(key, None)

    # ------------------------------------------------------------------
    # Hooks called by TieringOffloadingManager
    # ------------------------------------------------------------------

    def on_keys_inserted(self, keys: Collection[OffloadKey]) -> None:
        """Keys got a fresh primary slot: marks from an older copy are void."""
        for key in keys:
            self._forget_copy(key)

    def on_promotion_initiated(self, key: OffloadKey, req_id: str) -> None:
        self._reader[key] = req_id
        if SHARE_READS and mask_enabled():
            self._waiters[key] = set()

    def on_promotion_finished(
        self, transfer_job: TransferJob, successful_keys: Collection[OffloadKey]
    ) -> None:
        reader = transfer_job.req_context.req_id
        reader_alive = self._alive(reader)
        successful = set(successful_keys)
        now = time.monotonic()
        primary = self._m.primary_tier
        for key in transfer_job.keys:
            if self._reader.get(key) == reader:
                del self._reader[key]
            waiters = self._waiters.pop(key, None)
            if waiters:
                for r in waiters:
                    waiting = self._req_waiting.get(r)
                    if waiting is not None:
                        waiting.discard(key)
                        if not waiting:
                            del self._req_waiting[r]
                waiters.discard(reader)
            if key not in successful:
                continue
            self._copy_reader[key] = reader
            self._unclaimed.add(key)
            if waiters and key not in self._group:
                chunk = primary._policy.get(key)
                if chunk is not None and chunk.is_ready:
                    members = set(waiters)
                    if reader_alive:
                        members.add(reader)
                    # One reference held for the group until every member
                    # has loaded the chunk (or ended).
                    primary.prepare_read([key], transfer_job.req_context)
                    self._group[key] = _Group(members, now, transfer_job.req_context)
                    for r in members:
                        self._req_groups.setdefault(r, set()).add(key)

    def on_store_job_created(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            self._storing[key] = self._storing.get(key, 0) + 1

    def on_store_job_finished(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            n = self._storing.get(key, 0) - 1
            if n > 0:
                self._storing[key] = n
            else:
                self._storing.pop(key, None)

    def on_store_succeeded(
        self, tier: "SecondaryTierManager", transfer_job: TransferJob
    ) -> None:
        """Correct a cached "not there" verdict once the chunk is stored."""
        if not CONFIRM_STORES:
            return
        lm = getattr(tier, "_lookup_manager", None)
        if lm is None:
            return
        states = getattr(lm, "_lookup_state", None)
        if states is None:
            return
        for key in transfer_job.keys:
            st = states.get(key)
            if st is None or st.result is True:
                continue
            phase = st.phase.name
            if phase == "RESOLVED":
                st.result = True
            elif phase == "IN_FLIGHT":
                # The probe may come back False; supersede it with a new probe.
                st.generation = lm._next_generation
                lm._next_generation += 1
                st.phase = type(st.phase).PENDING
                st.result = None
                lm._lookup_batch.append((key, transfer_job.req_context, st.generation))

    def on_prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        sources = self._hit_source.get(req_context.req_id, {})
        counts: dict[str, int] = {}
        for key in keys:
            source = sources.pop(key, SRC_UNMASKED)
            counts[source] = counts.get(source, 0) + 1
        for source, n in counts.items():
            self._count(TieringOffloadingMetrics.MASK_SERVED_CHUNKS, n, (source,))

    def on_complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        if not self._group:
            return
        for key in keys:
            self._member_done(key, req_context.req_id)

    def _member_done(self, key: OffloadKey, req_id: str) -> None:
        group = self._group.get(key)
        if group is None or req_id not in group.members:
            return
        group.members.discard(req_id)
        groups = self._req_groups.get(req_id)
        if groups is not None:
            groups.discard(key)
            if not groups:
                del self._req_groups[req_id]
        if not group.members:
            self._release_hold(key)

    def _release_hold(self, key: OffloadKey) -> None:
        group = self._group.pop(key, None)
        if group is None:
            return
        for r in group.members:
            groups = self._req_groups.get(r)
            if groups is not None:
                groups.discard(key)
                if not groups:
                    del self._req_groups[r]
        primary = self._m.primary_tier
        chunk = primary._policy.get(key)
        if chunk is not None and chunk.is_ready and chunk.ref_cnt > 0:
            # Drop the group's reference; the mask frees the chunk at 0.
            primary.complete_read([key], group.req_context)

    def on_schedule_end(self) -> None:
        if not self._group:
            return
        now = time.monotonic()
        expired = [k for k, g in self._group.items() if now - g.created > HOLD_MAX_S]
        for key in expired:
            self._num_expired += 1
            self._count(TieringOffloadingMetrics.MASK_HOLDS_EXPIRED)
            if self._num_expired <= 20 or self._num_expired % 100 == 0:
                logger.warning(
                    "CPU mask: shared copy force-released key=%s members_left=%d "
                    "total=%d",
                    key,
                    len(self._group[key].members),
                    self._num_expired,
                )
            self._release_hold(key)

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        for key in self._req_waiting.pop(req_id, ()):
            waiters = self._waiters.get(key)
            if waiters is not None:
                waiters.discard(req_id)
        for key in list(self._req_groups.get(req_id, ())):
            self._member_done(key, req_id)
        self._hit_source.pop(req_id, None)

    def reset(self) -> None:
        """Primary tier is being reset: every chunk and hold goes away."""
        self._copy_reader.clear()
        self._unclaimed.clear()
        self._ownerless_taker.clear()
        self._storing.clear()
        self._reader.clear()
        self._waiters.clear()
        self._req_waiting.clear()
        self._group.clear()
        self._req_groups.clear()
        self._hit_source.clear()
