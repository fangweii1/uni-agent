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
    """Co-managed decode subtree shared by active requests with the same anchor.

    Distinct trajectories (e.g., turn >= 2 in multi-turn rollouts) each have a
    unique anchor and release their decode pins immediately on completion.
    Concurrent requests sharing an identical prompt tail (e.g., turn-1 GRPO
    branching) co-own one group and release its remaining decode pins when the
    last active holder completes (or earlier per block on ``BlockRemoved``).
    """

    anchor: _AnchorKey
    holders: set[str] = field(default_factory=set)
    decode_blocks: set[str] = field(default_factory=set)


@dataclass
class _ReplicaDecodeState:
    """Per-replica index for active decode groups and prompt-pinned block refs."""

    groups: dict[_AnchorKey, _DecodeGroup] = field(default_factory=dict)
    by_tail: dict[str | None, set[_AnchorKey]] = field(default_factory=dict)
    decode_block_to_group: dict[str, _DecodeGroup] = field(default_factory=dict)
    prompt_block_refs: dict[str, int] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.groups or self.by_tail or self.decode_block_to_group or self.prompt_block_refs)


@dataclass(frozen=True)
class _Booking:
    replica_id: str
    turn: int
    prompt_length: int
    prompt_hashes: tuple[str, ...] = ()
    anchor: _AnchorKey | None = None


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
        are skipped to avoid double-pinning.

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
                group = self._match_decode_group(replica_state, edge)
                if group is None:
                    continue
                group.decode_blocks.add(bh)
                replica_state.decode_block_to_group[bh] = group
                newly_pinned.append(bh)

            if newly_pinned:
                self._kv.incr_block_refs(replica_id, newly_pinned)
            return len(newly_pinned)

    def on_kv_blocks_removed(self, replica_id: str, block_hashes: list[str]) -> int:
        """Unpin tracked GPU decode blocks that the engine has evicted.

        vLLM only emits ``BlockRemoved`` when a block's engine ref-count is
        zero and it leaves the GPU cache pool (e.g., a finished sibling in a
        shared turn-1 group or a preempted sequence). Unpinning here keeps the
        held-block book accurate even before the last sibling releases.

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
                group = replica_state.decode_block_to_group.pop(bh, None)
                if group is None:
                    continue
                group.decode_blocks.discard(bh)
                unpinned.append(bh)

            if unpinned:
                self._kv.decr_block_refs(replica_id, unpinned)
            return len(unpinned)

    @staticmethod
    def _match_decode_group(replica_state: _ReplicaDecodeState, edge: StoredBlockEdge) -> _DecodeGroup | None:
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
            return best_non_empty

        # 2. Extend an existing live decode chain (Decode block #2, #3, ...).
        if edge.parent_hash is not None:
            parent_group = replica_state.decode_block_to_group.get(edge.parent_hash)
            if parent_group is not None:
                return parent_group

        # 3. Block-aligned prompt tail (remainder_bytes == b"").
        return aligned_group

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

    def _detach_decode_state(self, request_id: str, booking: _Booking) -> None:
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

        if replica_state.is_empty():
            del self._decode_by_replica[booking.replica_id]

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
        if update.prompt_ids and block_size > 0:
            # The routing memo assumes append-only prompts. Accounting accepts
            # replacements that rewrite the prefix, so intentionally recompute
            # all full blocks (and tail remainder) before touching a previous
            # dispatch.
            prompt_list = list(update.prompt_ids)
            hashes, _ = get_prefix_hashes_incremental(prompt_list, block_size, 0, 0)
            hash_strs = [str(h) for h in hashes]
            rem_start = len(hashes) * block_size
            rem_tokens = prompt_list[rem_start:]
            remainder_bytes = struct.pack(f">{len(rem_tokens)}I", *rem_tokens) if rem_tokens else b""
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
        booking = _Booking(update.node_id, turn, plen, tuple(hash_strs), anchor)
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
        self._detach_decode_state(rid, active)
        metrics[MetricKey.INFLIGHT_TURN_SUM] = -active.turn
        metrics[MetricKey.INFLIGHT_TOKENS] = -active.prompt_length
        self._incr(result, update.node_id, metrics)
        del self._active[rid]
        return result
