# SPDX-License-Identifier: Apache-2.0
"""MP-local L2 copies announced as STORAGE records with native identities."""

# Standard
from dataclasses import replace

# First Party
from lmcache.v1.client.kv_event_subscriber import KVEventLedger
from lmcache.v1.common.custom_types import (
    EventBinding,
    IPCCacheServerKey,
    KVEventProfile,
    KVEventRecord,
)
from lmcache.v1.mp_observability.event import EventType
from tests.v1.multiprocess.test_worker_liveness import (
    _event_key,
    _event_module,
    _publish_kv,
)

PROFILE = KVEventProfile("native-v1", 2)
BINDING = EventBinding(PROFILE, (3, 5), None)


def _bound_module():
    module, bus = _event_module(size=16)
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (10, 11, 12, 13), start=0, end=4, request_id="id"
    )
    module.bind_store(replace(key, event_bindings=(BINDING,)), [obj], PROFILE, 4, "s")
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj])
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="s")
    return module, bus, obj


def _l2(bus, event_type: EventType, obj, shared: bool = False) -> None:
    _publish_kv(bus, event_type, keys=[obj], sizes=[1], backend="fs", shared=shared)


def _events(module) -> list[tuple[str, str]]:
    events = module.read_kv_events("model", 0, 16, 1, PROFILE).events
    return [(e.kind, e.medium) for e in events]


def test_mp_local_l2_copy_is_announced_and_outlives_l1() -> None:
    module, bus, obj = _bound_module()
    _l2(bus, EventType.L2_KEYS_STORED, obj)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj])
    _l2(bus, EventType.L2_KEYS_DELETED, obj)
    assert _events(module) == [
        ("stored", "CPU"),
        ("stored", "STORAGE"),
        ("removed", "CPU"),
        ("removed", "STORAGE"),
    ]


def test_shared_l2_is_left_to_the_pool_publisher() -> None:
    module, bus, obj = _bound_module()
    _l2(bus, EventType.L2_KEYS_STORED, obj, shared=True)
    assert _events(module) == [("stored", "CPU")]


def test_l2_copy_of_an_incomplete_chunk_is_not_announced() -> None:
    module, bus = _event_module(size=16, world_size=2)
    obj = _event_key(1, world_size=2)
    key = IPCCacheServerKey.from_token_ids(
        "model", 2, 0, (10, 11, 12, 13), start=0, end=4, request_id="id"
    )
    module.bind_store(replace(key, event_bindings=(BINDING,)), [obj], PROFILE, 4, "s")
    _l2(bus, EventType.L2_KEYS_STORED, obj)  # rank 0 only
    assert module.read_kv_events("model", 0, 16, 2, PROFILE).events == []
    _l2(bus, EventType.L2_KEYS_STORED, _event_key(1, rank=1, world_size=2))
    events = module.read_kv_events("model", 0, 16, 2, PROFILE).events
    assert [(e.kind, e.medium) for e in events] == [("stored", "STORAGE")]


def test_ledger_counts_each_medium_on_its_own() -> None:
    ledger = KVEventLedger()

    def record(kind: str, medium: str) -> KVEventRecord:
        return KVEventRecord(1, kind, medium, "model", 1, BINDING, b"\0" * 32)

    assert ledger.apply(record("stored", "CPU"))
    assert ledger.apply(record("stored", "STORAGE"))
    [gone] = ledger.apply(record("removed", "CPU"))
    assert gone.medium == "CPU"
    assert {(e.medium, tuple(e.block_hashes)) for e in ledger.reset()} == {
        ("STORAGE", (3, 5))
    }


def test_new_profile_can_store_a_chunk_only_l2_still_holds() -> None:
    module, bus, obj = _bound_module()
    _l2(bus, EventType.L2_KEYS_STORED, obj)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj])
    new = KVEventProfile("native-v2", 2)
    module.find_event_profile = lambda model, world: new
    current = EventBinding(new, (7, 8), None)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (10, 11, 12, 13), start=0, end=4, request_id="id2"
    )
    module.bind_store(replace(key, event_bindings=(current,)), [obj], new, 4, "t")
    old = module.read_kv_events("model", 0, 16, 1, PROFILE).events
    assert [(e.kind, e.medium) for e in old][-1] == ("removed", "STORAGE")
    events = module.read_kv_events("model", 0, 16, 1, new).events
    assert [(e.kind, e.medium, e.binding) for e in events] == [
        ("stored", "STORAGE", current)
    ]
