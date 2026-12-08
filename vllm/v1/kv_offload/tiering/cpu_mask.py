# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-tier mask: make the primary (CPU) tier staging-only.

With ``TIERING_ALWAYS_FROM_STORAGE`` on (the default, see cpu/manager.py), a
CPU chunk is freed as soon as its last reader releases it. This module adds
the lookup-side gate on top of that: a CPU chunk is handed to a request only
if it came from a storage read that request is entitled to.

A primary-tier HIT is served when:
  * the key belongs to a shared-read group and the request is a member
    (it waited on that storage read while it was in flight), or
  * the chunk was just promoted from storage and nobody claimed it yet
    (the reader itself, another request, or the first request to ask when
    the reader already finished), or
  * the request owns the chunk (its own promotion), on every re-walk.

Any other ("foreign") CPU chunk -- a GPU->CPU store whose cascade to storage
is still in flight, or another live request's promoted chunk -- returns
HIT_PENDING: the request waits until the holder releases the chunk, the mask
frees it, and the next lookup reads it from storage. A ready, unreferenced
chunk with no live owner is dropped at once (nobody would ever release it),
and an owner idle for ``TIERING_MASK_STEAL_S`` loses its chunk (deadlock
breaker for requests that each own a chunk the other needs).

Counters (exported through the tiering metrics):
  * mask_served_chunks{source}: chunks loaded CPU->GPU, by where the data
    came from: own_read, shared_read, ownerless_take, unmasked.
  * mask_pending_chunks{reason}: first CPU-induced HIT_PENDING per
    (request, key): foreign_ready, group_nonmember, store_write_pending,
    foreign_promotion_pending.
  * mask_delayed_requests / mask_delay_seconds: requests held back by those
    HIT_PENDINGs, and the sum over them of the longest per-key wait.
  * mask_orphans_dropped / mask_steals / mask_holds_expired: safety nets.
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
# An owner that leaves its ready chunk unread this long, with no storage read
# of its own in flight, loses it to a waiting request.
STEAL_S = float(os.environ.get("TIERING_MASK_STEAL_S", "5"))
# After a successful store, correct a cached "not there" lookup verdict.
CONFIRM_STORES = _env_bool("TIERING_MASK_CONFIRM_STORES", True)

SRC_OWN = "own_read"
SRC_SHARED = "shared_read"
SRC_OWNERLESS = "ownerless_take"
SRC_UNMASKED = "unmasked"

PENDING_FOREIGN = "foreign_ready"
PENDING_GROUP = "group_nonmember"
PENDING_STORE_WRITE = "store_write_pending"
PENDING_FOREIGN_PROMO = "foreign_promotion_pending"


def mask_enabled() -> bool:
    return cpu_manager._ALWAYS_FROM_STORAGE


@dataclass(slots=True)
class _Group:
    members: set[str]
    reader: str
    created: float
    req_context: ReqContext


class CPUMask:
    """Lookup gate and bookkeeping; owned by TieringOffloadingManager."""

    def __init__(self, manager: "TieringOffloadingManager") -> None:
        self._m = manager
        # Promoted from storage, ready in CPU, not yet claimed by a lookup.
        self._promoted_keys: set[OffloadKey] = set()
        # Promoted chunk -> live request that owns it, and the reverse.
        self._owner: dict[OffloadKey, str] = {}
        self._owned_by_req: dict[str, set[OffloadKey]] = {}
        # Storage read in flight: key -> reading request.
        self._reader: dict[OffloadKey, str] = {}
        # Requests waiting on an in-flight read of key (shared-read mode).
        self._waiters: dict[OffloadKey, set[str]] = {}
        self._req_waiting: dict[str, set[OffloadKey]] = {}
        # Shared copies held for their members.
        self._group: dict[OffloadKey, _Group] = {}
        self._req_groups: dict[str, set[OffloadKey]] = {}
        # key -> (owner, first time a foreign request found it ready).
        self._foreign_since: dict[OffloadKey, tuple[str, float]] = {}

        # Metrics bookkeeping, per request.
        self._hit_source: dict[str, dict[OffloadKey, str]] = {}
        self._pending_seen: dict[str, set[OffloadKey]] = {}
        self._pending_since: dict[str, dict[OffloadKey, float]] = {}
        self._req_delay: dict[str, float] = {}
        # Set when the current lookup() returned a CPU-induced HIT_PENDING.
        self._lookup_was_pending = False

        self._num_steals = 0
        self._num_orphans = 0
        self._num_expired = 0

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------

    def _count(
        self, name: str, value: int | float = 1, labelvalues: tuple[str, ...] = ()
    ) -> None:
        self._m._metrics.increase_counter(name, value, labelvalues)

    def _record_hit(self, req_id: str, key: OffloadKey, source: str) -> None:
        self._hit_source.setdefault(req_id, {})[key] = source

    def _note_pending(self, req_id: str, key: OffloadKey, reason: str) -> None:
        self._lookup_was_pending = True
        # Start (or keep) the wait timer for this (request, key).
        self._pending_since.setdefault(req_id, {}).setdefault(key, time.monotonic())
        seen = self._pending_seen.setdefault(req_id, set())
        if key in seen:
            return
        seen.add(key)
        self._count(TieringOffloadingMetrics.MASK_PENDING_CHUNKS, 1, (reason,))
        if req_id not in self._req_delay:
            self._req_delay[req_id] = 0.0
            self._count(TieringOffloadingMetrics.MASK_DELAYED_REQUESTS)

    def begin_lookup(self) -> None:
        self._lookup_was_pending = False

    def end_lookup(self, key: OffloadKey, req_context: ReqContext) -> None:
        """A lookup that was not held back by the CPU tier resolves the key."""
        if self._lookup_was_pending:
            return
        pending = self._pending_since.get(req_context.req_id)
        if not pending:
            return
        t0 = pending.pop(key, None)
        if t0 is None:
            return
        req_id = req_context.req_id
        self._req_delay[req_id] = max(self._req_delay[req_id], time.monotonic() - t0)

    # ------------------------------------------------------------------
    # Lookup gate
    # ------------------------------------------------------------------

    def filter_primary(
        self, key: OffloadKey, req_context: ReqContext, primary_hit: LookupResult
    ) -> LookupResult | None:
        """Decide a primary-tier result.

        Returns the final result (HIT / HIT_PENDING), or None to continue
        with the secondary tiers (a primary MISS, or a dropped orphan).
        """
        req_id = req_context.req_id
        if primary_hit is LookupResult.HIT:
            group = self._group.get(key)
            if group is not None:
                if req_id in group.members:
                    self._promoted_keys.discard(key)
                    self._record_hit(
                        req_id, key, SRC_OWN if req_id == group.reader else SRC_SHARED
                    )
                    return LookupResult.HIT
                self._note_pending(req_id, key, PENDING_GROUP)
                return LookupResult.HIT_PENDING

            if key in self._promoted_keys:
                self._promoted_keys.discard(key)
                owner = self._owner.get(key)
                if owner is None:
                    # The reader already finished: the first taker owns it.
                    self._set_owner(key, req_id)
                    source = SRC_OWNERLESS
                else:
                    source = SRC_OWN if owner == req_id else SRC_SHARED
                self._record_hit(req_id, key, source)
                return LookupResult.HIT

            if self._owner.get(key) == req_id:
                # Own promoted chunk stays a HIT on every re-walk.
                self._foreign_since.pop(key, None)
                self._record_hit(req_id, key, SRC_OWN)
                return LookupResult.HIT

            if mask_enabled():
                if self._drop_orphan(key, req_context):
                    return None
                self._note_pending(req_id, key, PENDING_FOREIGN)
                return LookupResult.HIT_PENDING

            self._record_hit(req_id, key, SRC_UNMASKED)
            return LookupResult.HIT

        if primary_hit is LookupResult.HIT_PENDING:
            reader = self._reader.get(key)
            if reader is None:
                # GPU->CPU store still being written.
                self._note_pending(req_id, key, PENDING_STORE_WRITE)
            elif reader != req_id:
                waiters = self._waiters.get(key)
                if waiters is not None:
                    waiters.add(req_id)
                    self._req_waiting.setdefault(req_id, set()).add(key)
                self._note_pending(req_id, key, PENDING_FOREIGN_PROMO)
            # reader == req_id: its own storage read, not a CPU-induced wait.
            return LookupResult.HIT_PENDING

        return None

    def _set_owner(self, key: OffloadKey, req_id: str) -> None:
        self._owner[key] = req_id
        self._owned_by_req.setdefault(req_id, set()).add(key)

    def _clear_owner(self, key: OffloadKey) -> None:
        owner = self._owner.pop(key, None)
        if owner is None:
            return
        owned = self._owned_by_req.get(owner)
        if owned is not None:
            owned.discard(key)
            if not owned:
                del self._owned_by_req[owner]

    def _alive(self, req_id: str) -> bool:
        state = self._m._req_state.get(req_id)
        return state is not None and not state.is_finished

    def _has_read_in_flight(self, req_id: str) -> bool:
        if any(
            job.transfer_job.is_promotion
            and job.transfer_job.req_context.req_id == req_id
            for job in self._m._jobs.values()
        ):
            return True
        return any(req_id in d for d in self._m._pending_load_submissions.values())

    def _drop_orphan(self, key: OffloadKey, req_context: ReqContext) -> bool:
        """Remove a ready, unreferenced chunk nobody will release. True if removed."""
        primary = self._m.primary_tier
        chunk = primary._policy.get(key)
        if chunk is None or not chunk.is_ready or chunk.ref_cnt != 0:
            return False
        owner = self._owner.get(key)
        if owner is not None:
            now = time.monotonic()
            since = self._foreign_since.get(key)
            if since is None or since[0] != owner:
                self._foreign_since[key] = (owner, now)
                return False
            if now - since[1] < STEAL_S or self._has_read_in_flight(owner):
                return False
            self._clear_owner(key)
            self._num_steals += 1
            self._count(TieringOffloadingMetrics.MASK_STEALS)
            if self._num_steals <= 20 or self._num_steals % 100 == 0:
                logger.warning(
                    "CPU mask: chunk taken from idle owner key=%s owner=%s "
                    "request=%s waited_s=%.1f total=%d",
                    key,
                    owner,
                    req_context.req_id,
                    now - since[1],
                    self._num_steals,
                )
        else:
            self._num_orphans += 1
            self._count(TieringOffloadingMetrics.MASK_ORPHANS_DROPPED)
        primary._policy.remove(key)
        primary._free_chunk(chunk)
        primary._num_evictable_cache_chunks -= 1
        assert primary._num_evictable_cache_chunks >= 0
        self._foreign_since.pop(key, None)
        self._promoted_keys.discard(key)
        return True

    # ------------------------------------------------------------------
    # Hooks called by TieringOffloadingManager
    # ------------------------------------------------------------------

    def on_keys_inserted(self, keys: Collection[OffloadKey]) -> None:
        """Keys got a fresh primary slot: marks from an older copy are void."""
        for key in keys:
            self._promoted_keys.discard(key)
            self._clear_owner(key)
            self._foreign_since.pop(key, None)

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
            if waiters and key not in self._group:
                chunk = primary._policy.get(key)
                if chunk is not None and chunk.is_ready:
                    members = set(waiters)
                    if reader_alive:
                        members.add(reader)
                    # One reference held for the group until every member
                    # has loaded the chunk (or ended).
                    primary.prepare_read([key], transfer_job.req_context)
                    self._group[key] = _Group(
                        members, reader, now, transfer_job.req_context
                    )
                    for r in members:
                        self._req_groups.setdefault(r, set()).add(key)
            self._promoted_keys.add(key)
            if reader_alive:
                self._set_owner(key, reader)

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
        for key in self._owned_by_req.pop(req_id, ()):
            if self._owner.get(key) == req_id:
                del self._owner[key]
        for key in self._req_waiting.pop(req_id, ()):
            waiters = self._waiters.get(key)
            if waiters is not None:
                waiters.discard(req_id)
        for key in list(self._req_groups.get(req_id, ())):
            self._member_done(key, req_id)

        self._hit_source.pop(req_id, None)
        self._pending_seen.pop(req_id, None)
        delay = self._req_delay.pop(req_id, None)
        pending = self._pending_since.pop(req_id, None)
        if delay is not None:
            if pending:
                now = time.monotonic()
                delay = max(delay, max(now - t0 for t0 in pending.values()))
            self._count(TieringOffloadingMetrics.MASK_DELAY_SECONDS, delay)

    def reset(self) -> None:
        """Primary tier is being reset: every chunk and hold goes away."""
        self._promoted_keys.clear()
        self._owner.clear()
        self._owned_by_req.clear()
        self._reader.clear()
        self._waiters.clear()
        self._req_waiting.clear()
        self._group.clear()
        self._req_groups.clear()
        self._foreign_since.clear()
        self._hit_source.clear()
