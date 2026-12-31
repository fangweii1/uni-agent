# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DataStore's inflight accounting, independent of collectors and parsers."""

from __future__ import annotations

import logging
import struct
from collections import deque
from dataclasses import dataclass, field
from threading import Lock

from ..types import InflightUpdate, MetricKey, StoredBlockEdge
from ..utils.hash import get_prefix_hashes_incremental
from .capabilities import KVState, MetricsState, RequestState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AnchorKey:
    """Prompt-tail anchor from which a live request's decode blocks chain.

    ``tail_hash`` is the last full prompt block's local prefix hash (or ``None``
    when the prompt is shorter than ``block_size``). ``remainder_bytes`` is the
    uint32 big-endian encoding of any trailing ``len(prompt_ids) % block_size``
    tokens (empty when block-aligned).
    """

    tail_hash: str | None
    remainder_bytes: bytes


@dataclass
class _DecodeGroup:
    """Decode subtree shared by active requests with the same prompt-tail anchor.

    When a caller passes ``response_ids`` on release while sibling requests
    remain active in this group, leaf-to-root pruning unpins only that
    trajectory's exclusive decode branch immediately (preserving any shared
    prefix blocks still used by live siblings). When ``response_ids`` is
    omitted, the group falls back to co-managed release on the last holder's
    completion (or per block on ``BlockRemoved``).
    """

    anchor: _AnchorKey
    holders: set[str] = field(default_factory=set)
    decode_blocks: set[str] = field(default_factory=set)
    # Directed tree among currently pinned decode_blocks; None = anchor root.
    parent_of: dict[str, str | None] = field(default_factory=dict)
    children_of: dict[str | None, set[str]] = field(default_factory=dict)
    # Blocks released by an earlier sibling's response_ids (mapping hash ->
    # predecessor in the decode chain, or None for anchor root). Suppresses
    # late ZMQ BlockStored arrivals for that sibling while letting a live
    # sibling that shared a prefix block re-promote it upon diverging.
    released_blocks: dict[str, str | None] = field(default_factory=dict)


@dataclass
class _ReplicaDecodeState:
    """Per-replica index for active decode groups and prompt-pinned block refs."""

    groups: dict[_AnchorKey, _DecodeGroup] = field(default_factory=dict)
    by_tail: dict[str | None, set[_AnchorKey]] = field(default_factory=dict)
    decode_block_to_group: dict[str, _DecodeGroup] = field(default_factory=dict)
    released_block_to_group: dict[str, _DecodeGroup] = field(default_factory=dict)
    prompt_block_refs: dict[str, int] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (
            self.groups
            or self.by_tail
            or self.decode_block_to_group
            or self.released_block_to_group
            or self.prompt_block_refs
        )


@dataclass(frozen=True)
class _Booking:
    replica_id: str
    turn: int
    prompt_length: int
    prompt_hashes: tuple[str, ...] = ()
    anchor: _AnchorKey | None = None
    block_size: int = 0
    remainder_tokens: tuple[int, ...] = ()


@dataclass(frozen=True)
class InflightMetricsApplied:
    """A signed change and the metric values returned by the successful write."""

    node_id: str
    deltas: dict[str, int]
    values: dict[str, int | float]


@dataclass
class InflightResult:
    """Applied effects for the updater to observe, in accounting order."""

    metrics: list[InflightMetricsApplied] = field(default_factory=list)
    blocks_recorded: int | None = None


class InflightState:
    """Own dispatch transitions across DataStore's metrics, KV and request state.

    DataStore shares this capability with its backing stores. Active bookings
    survive collector recreation and optional request-memo eviction. Each
    dispatch transition is serialized independently of its caller.
    """

    def __init__(self, metrics: MetricsState, kv: KVState, requests: RequestState) -> None:
        self._metrics = metrics
        self._kv = kv
        self._requests = requests
        self._active: dict[str, _Booking] = {}
        self._anonymous: dict[str, deque[int]] = {}
        self._decode_by_replica: dict[str, _ReplicaDecodeState] = {}
        self._lock = Lock()

    def apply(self, update: InflightUpdate) -> InflightResult:
        with self._lock:
            if update.action == "acquire":
                return self._acquire(update)
            if update.action == "release":
                return self._release(update)
        raise ValueError(f"Unknown inflight action: {update.action}")

    def on_kv_blocks_stored(self, replica_id: str, edges: list[StoredBlockEdge]) -> int:
        """Pin newly stored GPU decode blocks chaining off live requests.

        Ignored while ``replica_id`` is gated for KV-stream replay/rebuild so
        replayed historical blocks never attach to live dispatches. Blocks
        already pinned as active prompt blocks on the replica (e.g., a
        concurrent prefill superset extending another active request's tail)
        or already released by an earlier sibling's ``response_ids`` are
        skipped.

        Returns:
            Number of newly pinned decode blocks added to the held-block book.
        """
        if not edges:
            return 0
        with self._lock:
            replica_state = self._decode_by_replica.get(replica_id)
            if replica_state is None or not replica_state.groups:
                return 0
            if self._kv.is_replica_gated(replica_id):
                return 0

            newly_pinned: list[str] = []
            for edge in edges:
                bh = edge.block_hash
                if bh in replica_state.prompt_block_refs:
                    continue
                if bh in replica_state.decode_block_to_group:
                    continue
                if bh in replica_state.released_block_to_group:
                    # Late ZMQ BlockStored for a block already released by an
                    # earlier sibling's response_ids — ignore without pinning.
                    continue

                match = self._match_decode_group(replica_state, edge)
                if match is None:
                    continue
                group, parent_in_group, repromote_from = match
                if repromote_from is not None:
                    newly_pinned.extend(self._repromote_released_ancestors(replica_state, group, repromote_from))
                self._pin_decode_block(replica_state, group, bh, parent_in_group)
                newly_pinned.append(bh)

            if newly_pinned:
                self._kv.incr_block_refs(replica_id, newly_pinned)
            return len(newly_pinned)

    def on_kv_blocks_removed(self, replica_id: str, block_hashes: list[str]) -> int:
        """Unpin tracked GPU decode blocks that the engine has evicted.

        Returns:
            Number of decode blocks unpinned from the held-block book.
        """
        if not block_hashes:
            return 0
        with self._lock:
            replica_state = self._decode_by_replica.get(replica_id)
            if replica_state is None or not replica_state.decode_block_to_group:
                return 0
            if self._kv.is_replica_gated(replica_id):
                return 0

            unpinned: list[str] = []
            for bh in block_hashes:
                group = replica_state.decode_block_to_group.get(bh)
                if group is None:
                    continue
                self._unpin_decode_block(replica_state, group, bh)
                unpinned.append(bh)

            if unpinned:
                self._kv.decr_block_refs(replica_id, unpinned)
            return len(unpinned)

    @staticmethod
    def _match_decode_group(
        replica_state: _ReplicaDecodeState,
        edge: StoredBlockEdge,
    ) -> tuple[_DecodeGroup, str | None, str | None] | None:
        """Return ``(group, parent_in_group, repromote_from)`` for ``edge``, or None."""
        # 1. Prefer an unaligned prompt tail whose non-empty remainder matches
        #    the stored block's leading token bytes (longest remainder wins).
        candidate_keys = replica_state.by_tail.get(edge.parent_hash)
        best_non_empty: _DecodeGroup | None = None
        best_rem_len = 0
        aligned_group: _DecodeGroup | None = None
        if candidate_keys:
            for anchor_key in candidate_keys:
                rem = anchor_key.remainder_bytes
                if not rem:
                    aligned_group = replica_state.groups[anchor_key]
                elif len(rem) > best_rem_len and edge.token_bytes.startswith(rem):
                    best_rem_len = len(rem)
                    best_non_empty = replica_state.groups[anchor_key]
        if best_non_empty is not None:
            return best_non_empty, None, None

        # 2. Extend an existing live decode chain (Decode block #2, #3, ...).
        if edge.parent_hash is not None:
            parent_group = replica_state.decode_block_to_group.get(edge.parent_hash)
            if parent_group is not None:
                return parent_group, edge.parent_hash, None
            # 2b. A live sibling shared a prefix block that an earlier sibling
            #     already unpinned before this branch diverged: re-promote the
            #     shared ancestor chain and attach the new branch block.
            released_group = replica_state.released_block_to_group.get(edge.parent_hash)
            if released_group is not None:
                return released_group, edge.parent_hash, edge.parent_hash

        # 3. Block-aligned prompt tail (remainder_bytes == b"").
        if aligned_group is not None:
            return aligned_group, None, None
        return None

    @staticmethod
    def _pin_decode_block(
        replica_state: _ReplicaDecodeState,
        group: _DecodeGroup,
        block_hash: str,
        parent_in_group: str | None,
    ) -> None:
        group.decode_blocks.add(block_hash)
        group.parent_of[block_hash] = parent_in_group
        group.children_of.setdefault(parent_in_group, set()).add(block_hash)
        replica_state.decode_block_to_group[block_hash] = group

    @staticmethod
    def _unpin_decode_block(
        replica_state: _ReplicaDecodeState,
        group: _DecodeGroup,
        block_hash: str,
    ) -> None:
        group.decode_blocks.discard(block_hash)
        replica_state.decode_block_to_group.pop(block_hash, None)
        parent = group.parent_of.pop(block_hash, None)
        siblings = group.children_of.get(parent)
        if siblings is not None:
            siblings.discard(block_hash)
            if not siblings:
                del group.children_of[parent]
        # Re-parent any orphaned children (e.g., after an engine BlockRemoved)
        # to the anchor root so parent/children maps stay consistent.
        orphans = group.children_of.pop(block_hash, None)
        if orphans:
            root_children = group.children_of.setdefault(None, set())
            for child in orphans:
                group.parent_of[child] = None
                root_children.add(child)

    def _repromote_released_ancestors(
        self,
        replica_state: _ReplicaDecodeState,
        group: _DecodeGroup,
        start_hash: str,
    ) -> list[str]:
        """Re-pin shared prefix blocks from ``released_blocks`` back into ``group``."""
        chain: list[tuple[str, str | None]] = []
        cur: str | None = start_hash
        visited: set[str] = set()
        while cur is not None and cur not in visited and cur in group.released_blocks:
            visited.add(cur)
            parent = group.released_blocks[cur]
            chain.append((cur, parent))
            if parent is None or parent in group.decode_blocks:
                break
            cur = parent

        repromoted: list[str] = []
        for bh, parent in reversed(chain):
            group.released_blocks.pop(bh, None)
            if replica_state.released_block_to_group.get(bh) is group:
                del replica_state.released_block_to_group[bh]
            if bh in group.decode_blocks or bh in replica_state.prompt_block_refs:
                continue
            effective_parent = parent if (parent is not None and parent in group.decode_blocks) else None
            self._pin_decode_block(replica_state, group, bh, effective_parent)
            repromoted.append(bh)
        return repromoted

    def _attach_decode_state(self, request_id: str, booking: _Booking) -> None:
        if not booking.prompt_hashes and booking.anchor is None:
            return
        replica_state = self._decode_by_replica.setdefault(booking.replica_id, _ReplicaDecodeState())
        for h in booking.prompt_hashes:
            replica_state.prompt_block_refs[h] = replica_state.prompt_block_refs.get(h, 0) + 1
        if booking.anchor is not None:
            group = replica_state.groups.get(booking.anchor)
            if group is None:
                group = _DecodeGroup(anchor=booking.anchor)
                replica_state.groups[booking.anchor] = group
                replica_state.by_tail.setdefault(booking.anchor.tail_hash, set()).add(booking.anchor)
            group.holders.add(request_id)

    def _detach_decode_state(
        self,
        request_id: str,
        booking: _Booking,
        response_ids: tuple[int, ...] | None = None,
    ) -> None:
        replica_state = self._decode_by_replica.get(booking.replica_id)
        if replica_state is None:
            return
        for h in booking.prompt_hashes:
            cnt = replica_state.prompt_block_refs.get(h, 0) - 1
            if cnt > 0:
                replica_state.prompt_block_refs[h] = cnt
            else:
                replica_state.prompt_block_refs.pop(h, None)

        if booking.anchor is not None:
            group = replica_state.groups.get(booking.anchor)
            if group is not None:
                group.holders.discard(request_id)
                if not group.holders:
                    self._teardown_decode_group(booking.replica_id, replica_state, group)
                elif response_ids is not None:
                    self._release_exact_branch(request_id, booking, replica_state, group, response_ids)

        if replica_state.is_empty():
            del self._decode_by_replica[booking.replica_id]

    def _release_exact_branch(
        self,
        request_id: str,
        booking: _Booking,
        replica_state: _ReplicaDecodeState,
        group: _DecodeGroup,
        response_ids: tuple[int, ...],
    ) -> None:
        """Unpin only this trajectory's leaf-to-root decode branch within a shared group."""
        if booking.block_size <= 0 or booking.anchor is None:
            return
        try:
            combined = list(booking.remainder_tokens) + list(response_ids)
            seed = 0
            parent_int = int(booking.anchor.tail_hash) if booking.anchor.tail_hash is not None else seed
            hashes, _ = get_prefix_hashes_incremental(combined, booking.block_size, parent_int, 0, seed=seed)
            branch_hashes = [str(h) for h in hashes]
        except (struct.error, ValueError, TypeError) as exc:
            logger.warning(
                "failed to hash response_ids for request=%s on %s (%s); falling back to shared-tree release",
                request_id,
                booking.replica_id,
                exc,
            )
            return

        unpinned: list[str] = []
        for idx in range(len(branch_hashes) - 1, -1, -1):
            bh = branch_hashes[idx]
            chain_parent = branch_hashes[idx - 1] if idx > 0 else None
            if bh in group.decode_blocks:
                if group.children_of.get(bh):
                    # Shared prefix block: live siblings still own children beneath bh.
                    break
                actual_parent = group.parent_of.get(bh, chain_parent)
                self._unpin_decode_block(replica_state, group, bh)
                unpinned.append(bh)
                group.released_blocks[bh] = actual_parent
                replica_state.released_block_to_group[bh] = group
            elif bh not in group.released_blocks and bh not in replica_state.prompt_block_refs:
                # Tombstone blocks whose ZMQ BlockStored has not arrived yet so a
                # late event cannot re-pin this released trajectory.
                if bh not in replica_state.released_block_to_group:
                    group.released_blocks[bh] = chain_parent
                    replica_state.released_block_to_group[bh] = group

        if unpinned:
            self._kv.decr_block_refs(booking.replica_id, unpinned)

    def _teardown_decode_group(
        self,
        replica_id: str,
        replica_state: _ReplicaDecodeState,
        group: _DecodeGroup,
    ) -> None:
        if group.decode_blocks:
            blocks = list(group.decode_blocks)
            for bh in blocks:
                replica_state.decode_block_to_group.pop(bh, None)
            group.decode_blocks.clear()
            self._kv.decr_block_refs(replica_id, blocks)
        group.parent_of.clear()
        group.children_of.clear()
        for bh in group.released_blocks:
            if replica_state.released_block_to_group.get(bh) is group:
                del replica_state.released_block_to_group[bh]
        group.released_blocks.clear()
        replica_state.groups.pop(group.anchor, None)
        tail_anchors = replica_state.by_tail.get(group.anchor.tail_hash)
        if tail_anchors is not None:
            tail_anchors.discard(group.anchor)
            if not tail_anchors:
                del replica_state.by_tail[group.anchor.tail_hash]

    def _incr(self, result: InflightResult, node_id: str, deltas: dict[str, int]) -> None:
        values = self._metrics.incr_metrics(node_id, deltas)
        result.metrics.append(InflightMetricsApplied(node_id, deltas, values))

    def _unpin(self, request_id: str) -> None:
        # The marker is the acquire-time truth, independent of request memos.
        marker = self._kv.pop_marker(request_id)
        if marker is not None:
            self._kv.decr_block_refs(marker["replica"], marker["hashes"])

    def _acquire(self, update: InflightUpdate) -> InflightResult:
        rid = update.request_id
        plen = len(update.prompt_ids)
        metrics = {
            MetricKey.INFLIGHT_COUNT: 1,
            MetricKey.INFLIGHT_TOKENS: plen,
            MetricKey.DISPATCHED_COUNT: 1,
            MetricKey.PROMPT_LEN_SUM: plen,
        }
        result = InflightResult()
        if rid is None:
            self._incr(result, update.node_id, metrics)
            self._anonymous.setdefault(update.node_id, deque()).append(plen)
            return result

        active = self._active.get(rid)
        turn = max(self._requests.get_turn(rid), active.turn if active else 0) + 1
        block_size = self._kv.get_block_size() or 0
        hash_strs: list[str] = []
        anchor: _AnchorKey | None = None
        rem_tokens: tuple[int, ...] = ()
        if update.prompt_ids and block_size > 0:
            # The routing memo assumes append-only prompts. Accounting accepts
            # replacements that rewrite the prefix, so intentionally recompute
            # all full blocks (and tail remainder) before touching a previous
            # dispatch.
            prompt_list = list(update.prompt_ids)
            hashes, _ = get_prefix_hashes_incremental(prompt_list, block_size, 0, 0)
            hash_strs = [str(h) for h in hashes]
            rem_start = len(hashes) * block_size
            rem_list = prompt_list[rem_start:]
            remainder_bytes = struct.pack(f">{len(rem_list)}I", *rem_list) if rem_list else b""
            rem_tokens = tuple(rem_list)
            tail_hash = hash_strs[-1] if hash_strs else None
            anchor = _AnchorKey(tail_hash=tail_hash, remainder_bytes=remainder_bytes)

        if active is not None:
            logger.warning(f"re-acquire without release request={rid} on {active.replica_id} — unwinding old dispatch")
            self._unpin(rid)
            self._detach_decode_state(rid, active)
            self._incr(
                result,
                active.replica_id,
                {
                    MetricKey.INFLIGHT_COUNT: -1,
                    MetricKey.INFLIGHT_TOKENS: -active.prompt_length,
                    MetricKey.INFLIGHT_TURN_SUM: -active.turn,
                },
            )
        if hash_strs:
            self._kv.incr_block_refs(update.node_id, hash_strs)
            result.blocks_recorded = self._kv.record_dispatch_blocks(update.node_id, hash_strs)
            self._kv.put_marker(rid, update.node_id, hash_strs)

        metrics[MetricKey.INFLIGHT_TURN_SUM] = turn
        self._incr(result, update.node_id, metrics)
        # Commit only after resolution and block/metric application succeed.
        self._requests.book_turn(rid, turn)
        self._requests.book_prompt_length(rid, plen)
        booking = _Booking(update.node_id, turn, plen, tuple(hash_strs), anchor, block_size, rem_tokens)
        self._active[rid] = booking
        self._attach_decode_state(rid, booking)
        return result

    def _release(self, update: InflightUpdate) -> InflightResult:
        rid = update.request_id
        result = InflightResult()
        metrics = {MetricKey.INFLIGHT_COUNT: -1, MetricKey.COMPLETED_COUNT: 1}
        if rid is None:
            pending = self._anonymous.get(update.node_id)
            if not pending:
                return result
            metrics[MetricKey.INFLIGHT_TOKENS] = -pending[0]
            self._incr(result, update.node_id, metrics)
            pending.popleft()
            if not pending:
                del self._anonymous[update.node_id]
            return result

        active = self._active.get(rid)
        if active is None or active.replica_id != update.node_id:
            # Unknown/duplicate/old-replica releases cannot debit a booking.
            return result
        self._unpin(rid)
        self._detach_decode_state(rid, active, response_ids=update.response_ids)
        metrics[MetricKey.INFLIGHT_TURN_SUM] = -active.turn
        metrics[MetricKey.INFLIGHT_TOKENS] = -active.prompt_length
        self._incr(result, update.node_id, metrics)
        del self._active[rid]
        return result
