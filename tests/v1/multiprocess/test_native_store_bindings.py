# SPDX-License-Identifier: Apache-2.0
"""Native STORE and LOOKUP descriptors, and the records they announce."""

# Standard
from dataclasses import replace
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import (
    EventBinding,
    IPCCacheServerKey,
    KVEventProfile,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.multiprocess.modules import kv_events
from lmcache.v1.transport.errors import InvalidRequestError
from lmcache.v1.transport.grpc.method_registry import get_method_codec_registry
from tests.v1.multiprocess.test_worker_liveness import (
    _event_key,
    _event_module,
    _publish_kv,
)

PROFILE = KVEventProfile("native-v1", 2)


@pytest.mark.parametrize("hashes", [(b"a", b"b"), (-4, -1), (2**64 - 2, 2**64 - 1)])
def test_store_binding_wire_preserves_native_hashes(hashes: tuple[Any, Any]) -> None:
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    bound = replace(key, event_bindings=(EventBinding(PROFILE, hashes, hashes[0]),))
    assert bound == key
    assert not bound.no_worker_id_version().event_bindings
    codec = get_method_codec_registry().by_full_name[
        "lmcache.mp.LMCacheDrivenService.Store"
    ]
    for original in (key, bound):
        wire = codec.request_encoder((original, 3, [[7]], b"event"), {})
        restored, *_ = codec.request_decoder(wire)
        assert restored.event_bindings == original.event_bindings
        assert restored.token_bytes == original.token_bytes


@pytest.mark.parametrize(("first", "last"), [("a", "b"), ("b", "a")])
def test_binding_lifetime_follows_transfers_and_l1_owners(
    first: str, last: str
) -> None:
    module, bus = _event_module()
    obj = _event_key(1)
    binding = EventBinding(PROFILE, (3, 5), None)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (10, 11, 12, 13), start=0, end=4, request_id="id"
    )
    key = replace(key, event_bindings=(binding,))
    module.bind_store(key, [obj], PROFILE, 4, "a")
    module.bind_store(key, [obj], PROFILE, 4, "b")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key=first)
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key=first)
    assert module.get_store_binding(obj) == (binding, key.token_bytes)
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="two")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key=last)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="one")
    assert module.get_store_binding(obj) == (binding, key.token_bytes)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="two")
    assert module.get_store_binding(obj) is None
    events = module.read_kv_events("model", 0, 8, 1, PROFILE).events
    assert [(e.kind, e.binding) for e in events] == [
        ("stored", binding),
        ("removed", binding),
    ]


def test_conflict_rejects_an_entire_store_before_binding() -> None:
    module, bus = _event_module()
    first, second = _event_key(1), _event_key(2)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="first"
    )
    a = EventBinding(PROFILE, (10, 11), None)
    b = EventBinding(PROFILE, (22, 23), 11)
    module.bind_store(replace(key, event_bindings=(a,)), [second], PROFILE, 4, "first")
    both = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(8)), start=0, end=8, request_id="next"
    )
    with pytest.raises(InvalidRequestError, match="conflict"):
        module.bind_store(
            replace(both, event_bindings=(a, b)), [first, second], PROFILE, 4, "next"
        )
    assert module.get_store_binding(first) is None
    assert module.get_store_binding(second) == (a, key.token_bytes)
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="first")
    assert module.get_store_binding(second) is None


def test_binding_slices_only_complete_chunks_and_checks_registered_profile() -> None:
    module, _ = _event_module()
    obj = _event_key(1)
    b = EventBinding(PROFILE, (12, 13), 11)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(10)), start=4, end=10, request_id="slice"
    )
    bound = replace(key, event_bindings=(b,))
    for profile in (None, KVEventProfile("other", 2), KVEventProfile("native-v1", 4)):
        with pytest.raises(InvalidRequestError, match="profile"):
            module.bind_store(bound, [obj], profile, 4, "bad")
    with pytest.raises(InvalidRequestError, match="parent"):
        module.bind_store(
            replace(bound, event_bindings=(replace(b, parent_block_hash=None),)),
            [obj],
            PROFILE,
            4,
            "bad",
        )
    with pytest.raises(InvalidRequestError, match="unsalted"):
        module.bind_store(replace(bound, cache_salt="other"), [obj], PROFILE, 4, "bad")
    assert module.get_store_binding(obj) is None
    module.bind_store(bound, [obj], PROFILE, 4, "good")
    assert module.get_store_binding(obj) == (b, key.token_bytes[16:32])


def test_event_loss_discards_native_binding_even_with_pending_store() -> None:
    module, bus = _event_module(bus=EventBus(EventBusConfig(max_queue_size=0)))
    obj = _event_key(1)
    b = EventBinding(PROFILE, (1, 2), None)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="lost"
    )
    module.bind_store(replace(key, event_bindings=(b,)), [obj], PROFILE, 4, "old")
    bus.publish(
        Event(EventType.MP_STORE_BINDINGS_RELEASED, metadata={"transfer_key": "old"})
    )
    with pytest.raises(InvalidRequestError, match="loss recovery"):
        module.bind_store(replace(key, event_bindings=(b,)), [obj], PROFILE, 4, "new")
    bus.stop()
    assert module.read_kv_events("model", 0, 8, 1, PROFILE).lost
    assert module.get_store_binding(obj) is None


_FIRST = EventBinding(PROFILE, (10, 11), None)
_SECOND = EventBinding(PROFILE, (12, 13), 11)


@pytest.mark.parametrize(
    ("start", "num_objects", "bindings", "match"),
    [
        pytest.param(
            0,
            2,
            (_FIRST, replace(_SECOND, parent_block_hash=99)),
            "parent",
            id="broken-chain",
        ),
        pytest.param(
            0,
            2,
            (_FIRST, replace(_SECOND, block_hashes=(12, 13, 14))),
            "geometry",
            id="wrong-hash-count",
        ),
        pytest.param(0, 2, (_FIRST,), "chunk range", id="missing-binding"),
        pytest.param(2, 1, (_SECOND,), "chunk range", id="unaligned-start"),
    ],
)
def test_malformed_bindings_reject_the_store_without_binding(
    start: int, num_objects: int, bindings: tuple[EventBinding, ...], match: str
) -> None:
    module, _ = _event_module()
    objects = [_event_key(i + 1) for i in range(num_objects)]
    end = start + 4 * num_objects
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(8)), start=start, end=end, request_id="bad"
    )
    with pytest.raises(InvalidRequestError, match=match):
        module.bind_store(
            replace(key, event_bindings=bindings), objects, PROFILE, 4, "bad"
        )
    assert all(module.get_store_binding(obj) is None for obj in objects)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: EventBinding(PROFILE, (), None), id="empty"),
        pytest.param(
            lambda: EventBinding(PROFILE, [1, 2], None),  # type: ignore[arg-type]
            id="mutable-hashes",
        ),
        pytest.param(lambda: EventBinding(PROFILE, (1, b"x"), None), id="mixed"),
        pytest.param(lambda: EventBinding(PROFILE, (1, 2), b"p"), id="mixed-parent"),
        pytest.param(lambda: EventBinding(PROFILE, (2**64, 1), None), id="above-u64"),
        pytest.param(
            lambda: EventBinding(PROFILE, (-(2**63) - 1, 1), None), id="below-i64"
        ),
        pytest.param(
            lambda: replace(
                IPCCacheServerKey.from_token_ids(
                    "model", 1, 0, (1, 2), start=0, end=2, request_id="id"
                ),
                event_bindings=[_FIRST],  # type: ignore[arg-type]
            ),
            id="mutable-bindings",
        ),
    ],
)
def test_invalid_binding_values_fail_at_construction(build: Any) -> None:
    with pytest.raises(ValueError):
        build()


def test_lookup_binding_checks_share_store_rules() -> None:
    module, _ = _event_module()
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(8)), start=0, end=8, request_id="id"
    )
    profiles = {"model": PROFILE}
    module.find_event_profile = lambda model, world: profiles.get(model)
    for bindings, model, first_chunk, num_chunks, match in (
        ((_FIRST,), "other", 0, 1, "profile"),
        ((_FIRST,), "model", 0, 2, "chunk range"),
        ((), "model", 2, 0, "chunk range"),
        ((_SECOND,), "model", 2, 1, "chunk range"),
        ((_SECOND,), "model", 0, 1, "parent"),
        ((_FIRST,), "model", 1, 1, "parent"),
        ((replace(_FIRST, block_hashes=(1, 2, 3)),), "model", 0, 1, "geometry"),
    ):
        with pytest.raises(InvalidRequestError, match=match):
            module.check_lookup_bindings(
                replace(key, model_name=model, event_bindings=bindings),
                first_chunk,
                num_chunks,
                4,
            )
    with pytest.raises(InvalidRequestError, match="unsalted"):
        module.check_lookup_bindings(
            replace(key, event_bindings=(_FIRST,), cache_salt="s"), 0, 1, 4
        )
    module.check_lookup_bindings(
        replace(key, event_bindings=(_FIRST, _SECOND)), 0, 2, 4
    )


def test_lookup_candidate_is_retained_only_when_its_chunk_commits() -> None:
    module, bus = _event_module(world_size=2)
    module.find_event_profile = lambda model, world: PROFILE
    key = IPCCacheServerKey.from_token_ids(
        "model", 2, None, tuple(range(8)), start=4, end=8, request_id="id"
    )
    key = replace(key, event_bindings=(_SECOND,))
    # One object per rank for the same chunk: one candidate.
    ranks = [_event_key(2, rank=rank, world_size=2) for rank in (0, 1)]
    module.offer_lookup_bindings(key, ranks[0], [ranks[0].chunk_hash], 1, 4)
    bus.stop()
    assert module.get_store_binding(ranks[0]) is None
    # Rank 1 commits first; the candidate is keyed by content, not rank.
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=ranks[1:], l1_tag="one")
    assert module.get_store_binding(ranks[0]) == (_SECOND, key.token_bytes[16:])
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=ranks[1:], l1_tag="one")
    assert module.get_store_binding(ranks[0]) is None
    # The candidate was consumed: a later commit is not bound by it.
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=ranks[1:], l1_tag="one")
    assert module.get_store_binding(ranks[0]) is None


def test_lookup_candidate_follows_l1_notifications_queued_before_it() -> None:
    """An older write and eviction still in the queue cannot consume it."""
    module, bus = _event_module()
    module.find_event_profile = lambda model, world: PROFILE
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    for event_type in (EventType.L1_WRITE_FINISHED, EventType.L1_KEYS_EVICTED):
        bus.publish(Event(event_type, metadata={"keys": [obj], "l1_tag": "old"}))
    module.offer_lookup_bindings(
        replace(key, event_bindings=(_FIRST,)), obj, [obj.chunk_hash], 0, 4
    )
    bus.publish(
        Event(EventType.L1_WRITE_FINISHED, metadata={"keys": [obj], "l1_tag": "new"})
    )
    bus.stop()
    assert module.get_store_binding(obj) == (_FIRST, key.token_bytes)


def test_retained_store_binding_wins_over_a_lookup_candidate() -> None:
    module, bus = _event_module()
    module.find_event_profile = lambda model, world: PROFILE
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    module.bind_store(replace(key, event_bindings=(_FIRST,)), [obj], PROFILE, 4, "s")
    other = replace(_FIRST, block_hashes=(7, 8))
    module.offer_lookup_bindings(
        replace(key, event_bindings=(other,)), obj, [obj.chunk_hash], 0, 4
    )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="s")
    assert module.get_store_binding(obj) == (_FIRST, key.token_bytes)


def test_lookup_candidate_from_an_earlier_profile_is_not_retained() -> None:
    """Workers re-registered under another profile; the old candidate is stale."""
    module, bus = _event_module()
    profiles = {"model": PROFILE}
    module.find_event_profile = lambda model, world: profiles.get(model)
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    module.offer_lookup_bindings(
        replace(key, event_bindings=(_FIRST,)), obj, [obj.chunk_hash], 0, 4
    )
    bus.stop()  # The offer is queued under the old profile.
    profiles["model"] = KVEventProfile("native-v2", 2)
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    assert module.get_store_binding(obj) is None
    current = EventBinding(profiles["model"], (7, 8), None)
    module.bind_store(
        replace(key, event_bindings=(current,)), [obj], profiles["model"], 4, "s"
    )
    assert module.get_store_binding(obj) == (current, key.token_bytes)


def test_lookup_checked_under_an_earlier_profile_keeps_the_current_candidate() -> None:
    """A delayed offer from before a re-registration does not replace it."""
    module, bus = _event_module()
    profiles = {"model": PROFILE}
    module.find_event_profile = lambda model, world: profiles.get(model)
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    profiles["model"] = KVEventProfile("native-v2", 2)
    current = EventBinding(profiles["model"], (7, 8), None)
    module.offer_lookup_bindings(
        replace(key, event_bindings=(current,)), obj, [obj.chunk_hash], 0, 4
    )
    module.offer_lookup_bindings(
        replace(key, event_bindings=(_FIRST,)), obj, [obj.chunk_hash], 0, 4
    )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    assert module.get_store_binding(obj) == (current, key.token_bytes)


def test_lookup_binding_from_an_earlier_profile_lives_until_l1_drops_it() -> None:
    """Like a STORE's: re-registered workers rebind the chunk after eviction."""
    module, bus = _event_module()
    profiles = {"model": PROFILE}
    module.find_event_profile = lambda model, world: profiles.get(model)
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    module.offer_lookup_bindings(
        replace(key, event_bindings=(_FIRST,)), obj, [obj.chunk_hash], 0, 4
    )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    profiles["model"] = KVEventProfile("native-v2", 2)
    current = EventBinding(profiles["model"], (7, 8), None)
    with pytest.raises(InvalidRequestError, match="conflicting"):
        module.bind_store(
            replace(key, event_bindings=(current,)), [obj], profiles["model"], 4, "s"
        )
    module.offer_lookup_bindings(
        replace(key, event_bindings=(current,)), obj, [obj.chunk_hash], 0, 4
    )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="two")
    assert module.get_store_binding(obj) == (_FIRST, key.token_bytes)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="one")
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="two")
    assert module.get_store_binding(obj) is None
    module.offer_lookup_bindings(
        replace(key, event_bindings=(current,)), obj, [obj.chunk_hash], 0, 4
    )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    assert module.get_store_binding(obj) == (current, key.token_bytes)


def test_lookup_candidates_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Old candidates age out; the newest stay usable."""
    monkeypatch.setattr(kv_events, "_LOOKUP_CANDIDATE_CACHE_SIZE", 4)
    module, bus = _event_module()
    module.find_event_profile = lambda model, world: PROFILE
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    objs = [_event_key(i) for i in range(1, 7)]
    for obj in objs:
        module.offer_lookup_bindings(
            replace(key, event_bindings=(_FIRST,)), obj, [obj.chunk_hash], 0, 4
        )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=objs, l1_tag="one")
    bound = [module.get_store_binding(obj) is not None for obj in objs]
    assert bound == [False] * 3 + [True] * 3


def test_chunk_hash_key_cannot_bind_a_store() -> None:
    """Such a key has no tokens, which a Stored record must carry."""
    module, _ = _event_module()
    obj = _event_key(1)
    key = IPCCacheServerKey.from_chunk_hashes(
        "model", 1, 0, [obj.chunk_hash], 0, 4, "id"
    )
    with pytest.raises(InvalidRequestError, match="chunk range"):
        module.bind_store(
            replace(key, event_bindings=(_FIRST,)), [obj], PROFILE, 4, "s"
        )


def test_lookup_hitting_l1_keeps_its_candidate_for_a_reload() -> None:
    """The resident copy can leave before the lookup's prefetch loads it again."""
    module, bus = _event_module()
    module.find_event_profile = lambda model, world: PROFILE
    obj = _event_key(1)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj])
    module.offer_lookup_bindings(
        replace(key, event_bindings=(_FIRST,)), obj, [obj.chunk_hash], 0, 4
    )
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj])
    assert module.get_store_binding(obj) is None
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj])
    events = module.read_kv_events("model", 0, 8, 1, PROFILE).events
    assert [(e.kind, e.binding) for e in events] == [
        ("stored", _FIRST),
        ("removed", _FIRST),
        ("stored", _FIRST),
    ]
