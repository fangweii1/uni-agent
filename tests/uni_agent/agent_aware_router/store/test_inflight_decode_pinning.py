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

"""Unit tests for live KV-event-driven decode block pinning and exact response_ids unpinning."""

from __future__ import annotations

import struct

import msgpack
import pytest
from omegaconf import OmegaConf

from uni_agent.agent_aware_router.balancer import KVCAwareBalancer
from uni_agent.agent_aware_router.collectors.collector import get_collector
from uni_agent.agent_aware_router.collectors.parse.vllm.kv import VLLMKVParser
from uni_agent.agent_aware_router.collectors.updater import default_updater
from uni_agent.agent_aware_router.store.data_store import DataStore
from uni_agent.agent_aware_router.store.kv_cache_store import KVCacheStore
from uni_agent.agent_aware_router.store.per_replica_store import PerReplicaStore
from uni_agent.agent_aware_router.store.per_request_store import PerRequestStore
from uni_agent.agent_aware_router.strategies import ReplicaInfo, route
from uni_agent.agent_aware_router.strategies.kvc_aware import KVCacheAwareStrategy
from uni_agent.agent_aware_router.types import InflightUpdate, Layer, MetricKey, OverloadMode, SlowCut

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

BLOCK_SIZE = 4


@pytest.fixture
def env(monkeypatch):
    """Fresh singleton stores, parser, and StoreUpdater wired together."""
    for cls in (KVCacheStore, PerReplicaStore, PerRequestStore):
        monkeypatch.setattr(cls, "_instance", None)
    store = DataStore()
    store.set_block_size(BLOCK_SIZE)
    parser = VLLMKVParser()
    updater = default_updater(lambda: parser.stats)

    def emit_kv(replica_id: str, *events: list) -> None:
        payload = msgpack.packb([0, list(events)])
        update = parser.parse(payload, replica_id)
        assert update is not None
        updater.apply_kv(update)

    def stored(
        block_hashes: list[str],
        parent: str | None,
        token_ids: list[int],
        block_size: int = BLOCK_SIZE,
        medium: str = "GPU",
    ) -> list:
        return ["BlockStored", block_hashes, parent, token_ids, block_size, None, medium]

    def removed(block_hashes: list[str], medium: str = "GPU") -> list:
        return ["BlockRemoved", block_hashes, medium]

    return store, parser, updater, emit_kv, stored, removed


def test_single_request_pins_decode_blocks_and_unpins_on_release(env):
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    assert store.inflight_block_count("s0") == 2

    # Engine stores the prompt blocks (already accounted for as prompt pins).
    emit_kv("s0", stored(["p0", "p1"], None, prompt))
    assert store.inflight_block_count("s0") == 2

    # Decode block #1, then multi-block batch (#2 and #3).
    emit_kv("s0", stored(["d1"], "p1", [101, 102, 103, 104]))
    assert store.inflight_block_count("s0") == 3
    emit_kv("s0", stored(["d2", "d3"], "d1", [105, 106, 107, 108, 109, 110, 111, 112]))
    assert store.inflight_block_count("s0") == 5

    # Duplicate BlockStored for an already-pinned decode block is idempotent.
    emit_kv("s0", stored(["d1"], "p1", [101, 102, 103, 104]))
    assert store.inflight_block_count("s0") == 5

    # Release unpins both prompt and decode blocks and cleans up internal state.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_unaligned_prompt_remainders_disambiguate_concurrent_groups(env):
    store, _, updater, emit_kv, stored, _ = env
    base = [1, 2, 3, 4]
    prompt_a = base + [10]  # remainder [10]
    prompt_b = base + [20]  # remainder [20]
    prompt_c = base  # aligned, remainder []

    updater.apply_inflight(InflightUpdate("acquire", "s0", "ra", tuple(prompt_a)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "rb", tuple(prompt_b)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "rc", tuple(prompt_c)))
    assert store.inflight_block_count("s0") == 1  # all share base block

    emit_kv("s0", stored(["p0"], None, base))
    # First decode block for each request matches its own anchor by remainder bytes.
    emit_kv("s0", stored(["da1"], "p0", [10, 101, 102, 103]))
    emit_kv("s0", stored(["da2"], "da1", [104, 105, 106, 107]))
    emit_kv("s0", stored(["db1"], "p0", [20, 201, 202, 203]))
    emit_kv("s0", stored(["dc1"], "p0", [30, 301, 302, 303]))
    assert store.inflight_block_count("s0") == 1 + 4

    # Releasing ra immediately unpins da1/da2 while rb and rc keep their decode blocks.
    updater.apply_inflight(InflightUpdate("release", "s0", "ra"))
    assert store.inflight_block_count("s0") == 1 + 2

    updater.apply_inflight(InflightUpdate("release", "s0", "rc"))
    assert store.inflight_block_count("s0") == 1 + 1

    updater.apply_inflight(InflightUpdate("release", "s0", "rb"))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_short_prompt_below_block_size_tracks_root_decode_block(env):
    store, _, updater, emit_kv, stored, _ = env
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", (7, 8)))
    assert store.inflight_block_count("s0") == 0

    # Unrelated root block does not match remainder [7, 8].
    emit_kv("s0", stored(["other"], None, [9, 9, 9, 9]))
    assert store.inflight_block_count("s0") == 0

    # Root block completing [7, 8] + decode tokens attaches, and follow-up blocks chain.
    emit_kv("s0", stored(["d1"], None, [7, 8, 90, 91]))
    emit_kv("s0", stored(["d2"], "d1", [92, 93, 94, 95]))
    assert store.inflight_block_count("s0") == 2

    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 0


def test_shared_prompt_group_releases_with_last_holder_and_honors_block_removed(env):
    store, _, updater, emit_kv, stored, removed = env
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r2", tuple(prompt)))
    assert store.inflight_block_count("s0") == 2

    emit_kv("s0", stored(["p0", "p1"], None, prompt))
    emit_kv("s0", stored(["d1a", "d1b"], "p1", [11, 12, 13, 14, 15, 16, 17, 18]))
    emit_kv("s0", stored(["d2a", "d2b"], "p1", [21, 22, 23, 24, 25, 26, 27, 28]))
    assert store.inflight_block_count("s0") == 6

    # r1 finishes first: shared group remains active because r2 is still running.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 6

    # If vLLM evicts r1's now-unreferenced decode blocks while r2 is running,
    # BlockRemoved unpins them immediately without breaking r2's later release.
    emit_kv("s0", removed(["d1a", "d1b"]))
    assert store.inflight_block_count("s0") == 4

    # r2 finishes last: all remaining decode blocks and prompt blocks unpin cleanly.
    updater.apply_inflight(InflightUpdate("release", "s0", "r2"))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_late_block_stored_after_release_does_not_leak(env):
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d1"], "p0", [10, 11, 12, 13]))
    assert store.inflight_block_count("s0") == 2

    # Release fires before the final decode BlockStored arrives over ZMQ.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 0

    emit_kv("s0", stored(["d2"], "d1", [14, 15, 16, 17]))
    emit_kv("s0", stored(["d_late"], "p0", [18, 19, 20, 21]))
    assert store.inflight_block_count("s0") == 0


def test_concurrent_prefill_superset_is_not_attached_to_shorter_request(env):
    store, _, updater, emit_kv, stored, _ = env
    short_prompt = [1, 2, 3, 4]
    long_prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r_short", tuple(short_prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r_long", tuple(long_prompt)))
    assert store.inflight_block_count("s0") == 3

    # r_long's prefill stores p1/p2 chaining off p0 (r_short's tail).
    emit_kv("s0", stored(["p0", "p1", "p2"], None, long_prompt))
    assert store.inflight_block_count("s0") == 3

    # r_long finishes while r_short is still running: p1/p2 must unpin cleanly.
    updater.apply_inflight(InflightUpdate("release", "s0", "r_long"))
    assert store.inflight_block_count("s0") == 1

    # r_short's own decode block still attaches and unpins cleanly.
    emit_kv("s0", stored(["ds1"], "p0", [50, 51, 52, 53]))
    assert store.inflight_block_count("s0") == 2
    updater.apply_inflight(InflightUpdate("release", "s0", "r_short"))
    assert store.inflight_block_count("s0") == 0


def test_reacquire_unwinds_old_decode_blocks_and_failed_reacquire_preserves_them(env):
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d1", "d2"], "p0", [10, 11, 12, 13, 14, 15, 16, 17]))
    assert store.inflight_block_count("s0") == 3

    # Invalid remainder token fails before touching the old dispatch.
    with pytest.raises(struct.error):
        updater.apply_inflight(InflightUpdate("acquire", "s1", "r1", (-1,)))
    assert store.inflight_block_count("s0") == 3

    # Valid re-acquire on s1 unwinds both prompt and decode pins on s0.
    updater.apply_inflight(InflightUpdate("acquire", "s1", "r1", (20, 21, 22, 23)))
    assert store.inflight_block_count("s0") == 0
    assert store.inflight_block_count("s1") == 1

    updater.apply_inflight(InflightUpdate("release", "s1", "r1"))
    assert store.inflight_block_count("s1") == 0
    assert not store.inflight._decode_by_replica


def test_gated_replay_events_do_not_attach_or_detach_live_decode_pins(env):
    store, parser, updater, emit_kv, stored, removed = env
    prompt = [1, 2, 3, 4]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d_live"], "p0", [10, 11, 12, 13]))
    assert store.inflight_block_count("s0") == 2

    # Stream disconnects and enters gated replay.
    store.invalidate_kv_replica("s0")
    parser.reset_replica("s0")

    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d_replayed"], "p0", [20, 21, 22, 23]))
    emit_kv("s0", removed(["d_live"]))
    # Neither replayed add nor replayed remove mutates live decode pins.
    assert store.inflight_block_count("s0") == 2

    # Once replay completes, live decode events attach again.
    store.mark_kv_replica_ready("s0")
    emit_kv("s0", stored(["d_after"], "p0", [30, 31, 32, 33]))
    assert store.inflight_block_count("s0") == 3

    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 0


def test_clear_event_discards_earlier_stored_edges_in_same_batch(env):
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    emit_kv(
        "s0",
        stored(["p0"], None, prompt),
        stored(["d_before_clear"], "p0", [10, 11, 12, 13]),
        ["AllBlocksCleared"],
        stored(["p0_new"], None, prompt),
        stored(["d_after_clear"], "p0_new", [20, 21, 22, 23]),
    )
    # Only d_after_clear survives AllBlocksCleared in the batch.
    assert store.inflight_block_count("s0") == 2

    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 0


def test_prompt_overlapping_live_decode_block_deduplicates_cleanly(env):
    store, _, updater, emit_kv, stored, _ = env
    prompt_a = [1, 2, 3, 4]
    decode_block = [10, 11, 12, 13]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "ra", tuple(prompt_a)))
    emit_kv("s0", stored(["p0"], None, prompt_a))
    emit_kv("s0", stored(["d1"], "p0", decode_block))
    assert store.inflight_block_count("s0") == 2

    # rb arrives whose prompt includes ra's live decode block.
    updater.apply_inflight(InflightUpdate("acquire", "s0", "rb", tuple(prompt_a + decode_block)))
    assert store.inflight_block_count("s0") == 2  # deduplicated in pin book

    updater.apply_inflight(InflightUpdate("release", "s0", "ra"))
    assert store.inflight_block_count("s0") == 2  # rb still pins both blocks

    updater.apply_inflight(InflightUpdate("release", "s0", "rb"))
    assert store.inflight_block_count("s0") == 0


def test_live_decode_pins_feed_capacity_token_routing_and_remaining_cap_overload(env):
    store, _, updater, emit_kv, stored, _ = env
    store.refresh_metrics(
        {
            "s0": {MetricKey.NUM_GPU_BLOCKS: 10},
            "s1": {MetricKey.NUM_GPU_BLOCKS: 10},
        }
    )
    strat = KVCacheAwareStrategy(
        load_threshold=0.5,
        layer_weights={Layer.GPU: 0.7, Layer.CPU: 0.2, Layer.SSD: 0.1},
        do_shortcut=False,
        slow_cut=SlowCut.CAPACITY_TOKEN_AWARE,
        overload_mode=OverloadMode.REMAINING_CAP,
        tie_tolerance=0.0,
        seed=0,
    )
    replicas = [ReplicaInfo(replica_id="s0"), ReplicaInfo(replica_id="s1")]
    # Give s1 1 unrelated held block so s0 (remaining=32) strictly beats s1 (remaining=28)
    # before decode grows, while s1 remains eligible (avail=36 >= 20) once s0 saturates.
    store.incr_block_refs("s1", ["other-active"])

    # Prompt occupies only 2/10 blocks on s0 -> avail=32 >= thresh=20 (not overloaded).
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    emit_kv("s0", stored(["p0", "p1"], None, prompt))
    assert not strat.is_overloaded(store, replicas[0])
    # Same-prefix request strictly prefers s0 (remaining=32 vs s1 remaining=28).
    assert route(strat, prompt, store, replicas, "r2")[0] == "s0"

    # r1 decodes 4 more blocks -> 6/10 held on s0 -> avail=16 < thresh=20 (overloaded!).
    emit_kv("s0", stored(["d1", "d2", "d3", "d4"], "p1", list(range(100, 116))))
    assert store.inflight_block_count("s0") == 6
    assert strat.is_overloaded(store, replicas[0])
    # Capacity gate now diverts incoming work away from saturated s0 to idle s1.
    assert route(strat, prompt, store, replicas, "r2")[0] == "s1"

    # After r1 completes, s0 returns below threshold.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1"))
    assert store.inflight_block_count("s0") == 0
    assert not strat.is_overloaded(store, replicas[0])
    assert route(strat, prompt, store, replicas, "r2")[0] == "s0"


def test_multi_replica_and_anonymous_isolation(env):
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]

    # Anonymous acquire (rid=None) pins neither prompt nor decode blocks.
    updater.apply_inflight(InflightUpdate("acquire", "s0", None, tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d_anon"], "p0", [50, 51, 52, 53]))
    assert store.inflight_block_count("s0") == 0
    updater.apply_inflight(InflightUpdate("release", "s0", None))

    # Empty-string request_id is a named request and stays isolated to its replica.
    updater.apply_inflight(InflightUpdate("acquire", "s0", "", tuple(prompt)))
    emit_kv("s1", stored(["p0"], None, prompt))
    emit_kv("s1", stored(["d_other_replica"], "p0", [60, 61, 62, 63]))
    assert store.inflight_block_count("s0") == 1
    assert store.inflight_block_count("s1") == 0

    emit_kv("s0", stored(["d_s0"], "p0", [70, 71, 72, 73]))
    assert store.inflight_block_count("s0") == 2
    # Non-GPU BlockStored events emit no GPU edges and never pin decode blocks.
    emit_kv("s0", stored(["d_cpu"], "d_s0", [80, 81, 82, 83], medium="CPU"))
    assert store.inflight_block_count("s0") == 2
    updater.apply_inflight(InflightUpdate("release", "s0", ""))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_response_ids_unpins_only_released_branch_in_shared_group(env):
    """Unaligned shared prompt (GRPO turn-1): r1 releases its exact branch while r2 stays pinned."""
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4, 10, 11]  # 1 full block + remainder [10, 11]
    r1_resp = [20, 21, 30, 31, 32, 33, 99]  # 2 full decode blocks + 1 partial trailing token
    r2_resp = [40, 41, 50, 51, 52, 53]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r2", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, [1, 2, 3, 4]))
    emit_kv("s0", stored(["d1a", "d1b"], "p0", [10, 11, 20, 21, 30, 31, 32, 33]))
    emit_kv("s0", stored(["d2a", "d2b"], "p0", [10, 11, 40, 41, 50, 51, 52, 53]))
    assert store.inflight_block_count("s0") == 5

    # r1 finishes first with response_ids -> unpins only d1a/d1b immediately.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1", response_ids=tuple(r1_resp)))
    assert store.inflight_block_count("s0") == 3  # p0 + d2a + d2b

    # r2 continues generating and then completes.
    emit_kv("s0", stored(["d2c"], "d2b", [60, 61, 62, 63]))
    assert store.inflight_block_count("s0") == 4
    updater.apply_inflight(InflightUpdate("release", "s0", "r2", response_ids=tuple(r2_resp + [60, 61, 62, 63])))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_response_ids_preserves_shared_decode_prefix_used_by_live_sibling(env):
    """When two siblings share a decode prefix block (e.g. '<think>'), keep it pinned for the live sibling."""
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]
    shared_blk = [10, 11, 12, 13]
    r1_leaf = [21, 22, 23, 24]
    r2_leaf = [31, 32, 33, 34]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r2", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d_shared"], "p0", shared_blk))
    emit_kv("s0", stored(["d1"], "d_shared", r1_leaf))
    emit_kv("s0", stored(["d2"], "d_shared", r2_leaf))
    assert store.inflight_block_count("s0") == 4

    # r1 releases: d1 unpins, d_shared stays pinned because d2 is still live beneath it.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1", response_ids=tuple(shared_blk + r1_leaf)))
    assert store.inflight_block_count("s0") == 3  # p0 + d_shared + d2

    updater.apply_inflight(InflightUpdate("release", "s0", "r2", response_ids=tuple(shared_blk + r2_leaf)))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_shared_decode_prefix_repromotes_when_sibling_diverges_after_earlier_release(env):
    """If r1 releases before r2 stores its divergent child, r2's divergence re-pins shared ancestors."""
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]
    shared_1 = [10, 11, 12, 13]
    shared_2 = [14, 15, 16, 17]
    r1_leaf = [21, 22, 23, 24]
    r2_leaf = [31, 32, 33, 34]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r2", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["ds1", "ds2"], "p0", shared_1 + shared_2))
    emit_kv("s0", stored(["d1"], "ds2", r1_leaf))
    assert store.inflight_block_count("s0") == 4

    # r1 finishes before r2 has emitted its divergent block d2.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1", response_ids=tuple(shared_1 + shared_2 + r1_leaf)))
    assert store.inflight_block_count("s0") == 1  # only prompt p0 pinned temporarily

    # r2 now emits d2 chaining off ds2 -> ds1 & ds2 re-promote alongside d2 (d1 stays unpinned).
    emit_kv("s0", stored(["d2"], "ds2", r2_leaf))
    assert store.inflight_block_count("s0") == 4  # p0 + ds1 + ds2 + d2

    updater.apply_inflight(InflightUpdate("release", "s0", "r2"))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_response_ids_tombstones_late_zmq_block_stored_while_sibling_active(env):
    """If r1 releases before its last decode BlockStored arrives over ZMQ, the late event is ignored."""
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2, 3, 4]
    d1a = [10, 11, 12, 13]
    d1b = [14, 15, 16, 17]
    d2a = [20, 21, 22, 23]

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r2", tuple(prompt)))
    emit_kv("s0", stored(["p0"], None, prompt))
    emit_kv("s0", stored(["d1a"], "p0", d1a))
    emit_kv("s0", stored(["d2a"], "p0", d2a))
    assert store.inflight_block_count("s0") == 3

    # r1 releases with full response_ids before d1b's ZMQ BlockStored arrives.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1", response_ids=tuple(d1a + d1b)))
    assert store.inflight_block_count("s0") == 2  # p0 + d2a

    # Late ZMQ arrival of d1b must NOT re-pin d1b or d1a.
    emit_kv("s0", stored(["d1b"], "d1a", d1b))
    assert store.inflight_block_count("s0") == 2

    updater.apply_inflight(InflightUpdate("release", "s0", "r2"))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_short_prompt_and_edge_response_ids_in_shared_group(env):
    """Short prompt (< block_size), empty response_ids, and invalid response_ids fallback cleanly."""
    store, _, updater, emit_kv, stored, _ = env
    prompt = [1, 2]  # < BLOCK_SIZE (4)

    updater.apply_inflight(InflightUpdate("acquire", "s0", "r1", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r2", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r3", tuple(prompt)))
    updater.apply_inflight(InflightUpdate("acquire", "s0", "r4", tuple(prompt)))
    emit_kv("s0", stored(["d1"], None, [1, 2, 10, 11]))
    emit_kv("s0", stored(["d2"], None, [1, 2, 20, 21]))
    assert store.inflight_block_count("s0") == 2

    # Empty response_ids leaves sibling decode blocks intact.
    updater.apply_inflight(InflightUpdate("release", "s0", "r3", response_ids=()))
    assert store.inflight_block_count("s0") == 2

    # Malformed negative response_ids logs a warning and falls back without failing release.
    updater.apply_inflight(InflightUpdate("release", "s0", "r4", response_ids=(-1, 2, 3, 4)))
    assert store.inflight_block_count("s0") == 2

    # r1 exact release unpins only d1.
    updater.apply_inflight(InflightUpdate("release", "s0", "r1", response_ids=(10, 11)))
    assert store.inflight_block_count("s0") == 1

    # r2 releases last -> cleans up everything.
    updater.apply_inflight(InflightUpdate("release", "s0", "r2"))
    assert store.inflight_block_count("s0") == 0
    assert not store.inflight._decode_by_replica


def test_balancer_release_server_optional_response_ids_and_protocol_compatibility(env):
    """End-to-end balancer path preserves verl #7115 compatibility while enabling exact unpinning."""
    store, _, updater, emit_kv, stored, _ = env

    class _SyncOnlyManager:
        def __init__(
            self,
            collectors_config,
            collection_names,
            server_addresses=None,
            kv_event_endpoints=None,
            balancer_handler=None,
        ):
            self._collectors = [
                c
                for c in (
                    get_collector(name, collectors_config, balancer_handler=balancer_handler)
                    for name in collection_names
                )
                if not getattr(c._transport, "is_async", True)
            ]

        def start(self):
            for c in self._collectors:
                c.start()

        def stop(self):
            for c in self._collectors:
                c.stop()

    cfg = OmegaConf.create(
        {
            "strategy": {
                "_target_": "uni_agent.agent_aware_router.config.strategy.KVCAwareStrategyConfig",
                "load_threshold": 0.5,
            }
        }
    )
    balancer = KVCAwareBalancer({"s0": "h0", "s1": "h1"}, cfg, provider_factory=_SyncOnlyManager)
    try:
        # Backward-compatible verl #7115 release contract stays unchanged.
        assert balancer.require_release_fields() == ["request_id"]

        # Existing 2-arg on_release callbacks continue working when response_ids is omitted.
        two_arg_events: list[tuple[str, str | None]] = []

        def legacy_cb(sid: str, rid: str | None) -> None:
            two_arg_events.append((sid, rid))

        store.refresh_metrics(
            {
                "s0": {MetricKey.NUM_GPU_BLOCKS: 10},
                "s1": {MetricKey.NUM_GPU_BLOCKS: 10},
            }
        )
        prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        # Acquire r1 & r2 on s0 (pin s1 full temporarily so both route to s0).
        store.incr_block_refs("s1", [f"fill-{i}" for i in range(10)])
        assert balancer.acquire_server("r1", prompt)[0] == "s0"
        assert balancer.acquire_server("r2", prompt)[0] == "s0"
        store.decr_block_refs("s1", [f"fill-{i}" for i in range(10)])

        emit_kv("s0", stored(["p0", "p1"], None, prompt))
        r1_decode = list(range(100, 116))  # 4 blocks
        r2_decode = list(range(200, 208))  # 2 blocks
        emit_kv("s0", stored(["d1a", "d1b", "d1c", "d1d"], "p1", r1_decode))
        emit_kv("s0", stored(["d2a", "d2b"], "p1", r2_decode))
        assert store.inflight_block_count("s0") == 8  # 2 prompt + 4 r1 + 2 r2 (over 50% threshold)

        # Releasing r1 with response_ids immediately drops s0 from 8 -> 4 blocks (<= 50%).
        balancer.release_server("s0", request_id="r1", response_ids=r1_decode)
        assert store.inflight_block_count("s0") == 4

        # Legacy 2-arg release (response_ids=None) invokes 2-arg listeners and cleans up r2.
        balancer.register_call_back("on_release", legacy_cb)
        balancer.release_server("s0", request_id="r2")
        assert two_arg_events == [("s0", "r2")]
        assert store.inflight_block_count("s0") == 0
        assert balancer.get_total_inflight() == 0
    finally:
        balancer._provider.stop()
