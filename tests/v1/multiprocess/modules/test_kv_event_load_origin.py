# SPDX-License-Identifier: Apache-2.0
"""CPU KV events for chunks that a LOOKUP loads into the local L1.

A chunk can become readable in a server's L1 without that server's engine
ever storing it: a LOOKUP prefetches it from a tier another server filled (a
shared L2, or a P2P peer attached as an L2 adapter). These tests drive the
real LookupModule, prefetch controller, L1 manager, filesystem L2 adapter,
event bus and KVEventModule on CPU.

Simulated parts: there is no engine and no GPU, so object payloads are filled
CPU buffers, and the server that originally stored the chunks is a second
storage manager writing through its own L1 into the same L2 directory. P2P
transport is not exercised here; a P2P peer reaches the same prefetch
admission as any other L2 adapter.
"""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from unittest.mock import MagicMock
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import (
    EventBinding,
    IPCCacheServerKey,
    KVEventProfile,
    KVEventRecord,
)
from lmcache.v1.common.token_codec import TOKEN_STRIDE
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MemoryLayoutDesc,
    ObjectKey,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    L2AdaptersConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.mp_observability import event_bus as event_bus_module
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.kv_events import KVEventModule
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.transport.errors import InvalidRequestError

MODEL = "model"
CHUNK = 16
HASH_ALGORITHM = "blake3"
LAYOUT = MemoryLayoutDesc([torch.Size([CHUNK, 8])], [torch.float16])
WAIT_SECONDS = 30.0


def _tokens(num_chunks: int, first: int = 1) -> list[int]:
    return list(range(first, first + num_chunks * CHUNK))


def _lookup_key(
    tokens: list[int], request_id: str, start: int = 0
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        MODEL, 1, None, tokens, start=start, end=len(tokens), request_id=request_id
    )


def _chunk_hashes(tokens: list[int]) -> list[bytes]:
    return TokenHasher(CHUNK, HASH_ALGORITHM).compute_packed_chunk_hashes(
        _lookup_key(tokens, "hashes").token_bytes
    )


def _object_keys(tokens: list[int]) -> list[ObjectKey]:
    return ipc_key_to_object_keys(
        _lookup_key(tokens, "keys"),
        _chunk_hashes(tokens),
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0]


def _storage_config(
    l2_dir: Path | None, prefetch_policy: str = "default"
) -> StorageManagerConfig:
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=4 * 1024 * 1024, use_lazy=False, shm_name=""
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[] if l2_dir is None else [FSL2AdapterConfig(str(l2_dir))]
        ),
        prefetch_policy=prefetch_policy,
    )


def _flush(bus: EventBus) -> None:
    """Dispatch every queued event, then resume the drain thread."""
    bus.stop()
    bus.start()


@dataclass
class _Server:
    """The modules of one MP server that issues LOOKUPs and never STOREs."""

    bus: EventBus
    ctx: MPCacheServerContext
    lookup: LookupModule
    events: KVEventModule | None

    def load(self, tokens: list[int], request_id: str, start: int = 0) -> int | None:
        """LOOKUP ``tokens`` and wait for the prefetch; return the hit tokens."""
        make_key = _lookup_key if self.events is None else _bound_key
        self.lookup.lookup(make_key(tokens, request_id, start), tp_size=1)
        hit = self.lookup.wait_prefetch_status(request_id, WAIT_SECONDS)
        _flush(self.bus)
        return hit

    def release(self, tokens: list[int], request_id: str, start: int = 0) -> None:
        """Release the lookup's read locks, as an engine does after its retrieve."""
        self.lookup.free_lookup_locks(_lookup_key(tokens, request_id, start), tp_size=1)
        _flush(self.bus)

    def records(self) -> list[KVEventRecord]:
        assert self.events is not None
        batch = self.events.read_kv_events(MODEL, 0, 256, 1, PROFILE)
        assert not batch.lost
        return batch.events


@dataclass
class _Harness:
    """Servers sharing one event bus and one L2 directory."""

    bus: EventBus
    l2_dir: Path
    contexts: list[MPCacheServerContext] = field(default_factory=list)

    def seed_l2(self, tokens: list[int]) -> None:
        """Store ``tokens`` into the shared L2 through another server's L1.

        Stands in for the engine that originally computed the chunks. The
        writer is closed before any server under test subscribes, so its L1
        notifications cannot be mistaken for the reader's.
        """
        keys = _object_keys(tokens)
        in_l2: set[ObjectKey] = set()
        all_in_l2 = threading.Event()

        def on_l2_stored(event: Event) -> None:
            in_l2.update(event.metadata["keys"])
            if in_l2.issuperset(keys):
                all_in_l2.set()

        self.bus.subscribe(EventType.L2_KEYS_STORED, on_l2_stored)
        writer = StorageManager(_storage_config(self.l2_dir))
        try:
            reserved = writer.reserve_write(keys, LAYOUT)
            assert set(reserved) == set(keys)
            for memory in reserved.values():
                tensor = memory.get_tensor(0)
                assert tensor is not None
                tensor.fill_(1)
            writer.finish_write(keys, l1_owners_of(reserved))
            assert all_in_l2.wait(WAIT_SECONDS), "the writer never reached the L2"
        finally:
            writer.close()
            _flush(self.bus)

    def server(
        self,
        prefetch_policy: str = "default",
        shares_l2: bool = True,
    ) -> _Server:
        """Start a server with its own L1, by default on the shared L2 directory."""
        ctx = MPCacheServerContext(
            _storage_config(self.l2_dir if shares_l2 else None, prefetch_policy),
            chunk_size=CHUNK,
        )
        self.contexts.append(ctx)
        ctx.layout_desc_registry.register(
            MODEL,
            1,
            LAYOUT,
            chunk_size=CHUNK,
            hash_algorithm=HASH_ALGORITHM,
            attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1]),
        )
        return _Server(self.bus, ctx, LookupModule(ctx), events=None)


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Harness]:
    """A live event bus installed as the process singleton, plus an L2 directory."""
    bus = EventBus(EventBusConfig())
    monkeypatch.setattr(event_bus_module, "_global_bus", bus)
    l2_dir = tmp_path / "shared-l2"
    l2_dir.mkdir()
    bus.start()
    built = _Harness(bus, l2_dir)
    try:
        yield built
    finally:
        for ctx in reversed(built.contexts):
            ctx.close()
        bus.stop()


@pytest.mark.parametrize("covered_chunks", [0, 1])
def test_load_into_retained_l1_is_announced_without_a_local_store(
    harness: _Harness, covered_chunks: int
) -> None:
    """A LOOKUP-only server announces the chunks its prefetch retained in L1.

    ``covered_chunks`` models a prefix the engine already holds: the lookup
    starts after it, and the first loaded chunk still names its real parent.
    """
    tokens = _tokens(4)
    harness.seed_l2(tokens)
    server = _wired_server(harness)
    bindings = _bindings(4)
    packed = _lookup_key(tokens, "packed").token_bytes
    stride = CHUNK * TOKEN_STRIDE
    start = covered_chunks * CHUNK
    loaded = range(covered_chunks, 4)

    # A lookup that finds nothing offers bindings, which is not a placement.
    assert server.load(_tokens(4, first=1000), "miss") == 0
    assert server.records() == []

    assert server.load(tokens, "load", start=start) == len(tokens)

    assert [(r.kind, r.medium, r.binding, r.token_bytes) for r in server.records()] == [
        (
            "stored",
            "CPU",
            bindings[index],
            packed[index * stride : (index + 1) * stride],
        )
        for index in loaded
    ]

    # A request that ends without retrieving, as a cancelled one does, leaves
    # the retained copies readable, so their placements stay.
    server.release(tokens, "load", start=start)
    assert [r.kind for r in server.records()] == ["stored"] * len(loaded)

    # Losing the server's only local copies withdraws exactly those chunks.
    keys = _object_keys(tokens)
    assert server.ctx.storage_manager.delete_l1_keys(keys) == (len(loaded), 0)
    _flush(harness.bus)
    assert [(r.kind, r.binding) for r in server.records()[len(loaded) :]] == [
        ("removed", bindings[index]) for index in loaded
    ]


def test_l1_hit_announces_a_chunk_whose_binding_was_unknown(
    harness: _Harness,
) -> None:
    """A LOOKUP that hits L1 commits nothing but still names the resident chunks."""
    tokens = _tokens(2)
    harness.seed_l2(tokens)
    server = _wired_server(harness)
    assert replace(server, events=None).load(tokens, "unbound") == len(tokens)
    assert server.records() == []

    assert server.load(tokens, "hit") == len(tokens)
    assert [(r.kind, r.binding) for r in server.records()] == [
        ("stored", binding) for binding in _bindings(2)
    ]
    assert server.load(tokens, "again") == len(tokens)
    assert len(server.records()) == 2


def test_temporary_prefetch_copy_is_withdrawn_when_its_reader_finishes(
    harness: _Harness,
) -> None:
    """A buffer-only prefetch leaves no placement behind its temporary copy."""
    tokens = _tokens(2)
    harness.seed_l2(tokens)
    server = _wired_server(harness, prefetch_policy="skip_l1")

    assert server.load(tokens, "temporary") == len(tokens)
    assert [r.kind for r in server.records()] == ["stored", "stored"]

    server.release(tokens, "temporary")
    assert [(r.kind, r.binding) for r in server.records()[2:]] == [
        ("removed", binding) for binding in _bindings(2)
    ]


@pytest.mark.parametrize(
    "has_consumer, shares_l2",
    [(False, True), (True, False)],
    ids=["no-consumer", "no-l2"],
)
def test_lookup_publishes_no_binding_when_it_cannot_lead_to_an_announcement(
    harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
    has_consumer: bool,
    shares_l2: bool,
) -> None:
    """A lookup unpacks no tokens when nothing could use the binding.

    Without a token consumer the lookup still loads. A server without an L2
    adapter has nothing to load, so it has nothing to bind.
    """
    tokens = _tokens(2)
    harness.seed_l2(tokens)
    if has_consumer:
        harness.bus.subscribe(EventType.MP_TOKENS, lambda event: None)
    server = harness.server(shares_l2=shares_l2)
    published: list[EventType] = []
    publish = harness.bus.publish

    def recording_publish(event: Event) -> None:
        published.append(event.event_type)
        publish(event)

    monkeypatch.setattr(harness.bus, "publish", recording_publish)

    assert server.load(tokens, "quiet") == (len(tokens) if shares_l2 else 0)

    assert EventType.MP_LOOKUP_PREFETCH_START in published
    assert EventType.MP_TOKENS not in published


PROFILE = KVEventProfile("native-v1", CHUNK // 2)


def _bindings(num_chunks: int, first_chunk: int = 0) -> tuple[EventBinding, ...]:
    """One binding per chunk from ``first_chunk``, two blocks each, chained."""
    return tuple(
        EventBinding(
            PROFILE, (2 * index, 2 * index + 1), 2 * index - 1 if index else None
        )
        for index in range(first_chunk, first_chunk + num_chunks)
    )


def _wired_server(
    harness: _Harness,
    profile: KVEventProfile | None = PROFILE,
    prefetch_policy: str = "default",
) -> _Server:
    """A server whose KVEventModule is built and wired by ``create``.

    A None profile builds without the LMCache-driven transfer module, as an
    engine-driven-only server does.
    """
    server = harness.server(prefetch_policy)
    built: list[object] = [server.lookup]
    if profile is not None:
        transfer = MagicMock(spec=LMCacheDrivenTransferModule)
        transfer.find_event_profile.side_effect = lambda model, world: (
            profile if model == MODEL else None
        )
        built.append(transfer)
    events = KVEventModule.create(
        MagicMock(
            engine_context=server.ctx,
            mp_config=MagicMock(kv_event_log_size=256),
            built=built,
        )
    )
    assert isinstance(events, KVEventModule)
    return replace(server, events=events)


def _bound_key(tokens: list[int], request_id: str, start: int = 0) -> IPCCacheServerKey:
    first_chunk = start // CHUNK
    return replace(
        _lookup_key(tokens, request_id, start),
        event_bindings=_bindings(len(tokens) // CHUNK - first_chunk, first_chunk),
    )


@pytest.mark.parametrize("start", [0, CHUNK])
def test_loaded_chunks_keep_lookup_bindings_while_in_l1(
    harness: _Harness, start: int
) -> None:
    """Each chunk loaded from L2 keeps its LOOKUP binding until it leaves L1.

    ``start`` models an engine-covered prefix.
    """
    tokens = _tokens(3)
    harness.seed_l2(tokens)
    server = _wired_server(harness)
    events = server.events
    assert events is not None
    keys = _object_keys(tokens)
    covered_chunks = start // CHUNK

    # A miss commits nothing, so its bindings are never retained.
    server.lookup.lookup(_bound_key(_tokens(3, 1000), "miss"), tp_size=1)
    assert server.lookup.wait_prefetch_status("miss", WAIT_SECONDS) == 0
    _flush(harness.bus)

    server.lookup.lookup(_bound_key(tokens, "load", start), tp_size=1)
    assert server.lookup.wait_prefetch_status("load", WAIT_SECONDS) == len(tokens)
    session = server.ctx.session_manager.get("load")
    assert session is not None and session.lookup_ipc_key is not None
    assert session.lookup_ipc_key.event_bindings == ()
    _flush(harness.bus)
    bindings = _bindings(3)
    packed = _lookup_key(tokens, "packed").token_bytes
    stride = CHUNK * TOKEN_STRIDE
    assert [events.get_store_binding(key) for key in keys] == [
        (bindings[i], packed[i * stride : (i + 1) * stride])
        if i >= covered_chunks
        else None
        for i in range(3)
    ]
    miss_keys = _object_keys(_tokens(3, 1000))
    assert all(events.get_store_binding(key) is None for key in miss_keys)

    # Ending the request leaves the copies readable, so the bindings stay.
    server.release(tokens, "load", start)
    server.lookup.end_session("load")
    _flush(harness.bus)
    assert events.get_store_binding(keys[2]) == (bindings[2], packed[2 * stride :])
    server.ctx.storage_manager.delete_l1_keys(keys)
    _flush(harness.bus)
    assert all(events.get_store_binding(key) is None for key in keys)


@pytest.mark.parametrize(
    ("profile", "start", "num_bindings", "match"),
    [
        pytest.param(None, 0, 2, "profile", id="engine-driven-only"),
        pytest.param(KVEventProfile("other", 8), 0, 2, "profile", id="other"),
        pytest.param(PROFILE, 0, 1, "chunk range", id="too-few"),
        pytest.param(PROFILE, 2 * CHUNK, 1, "chunk range", id="all-covered"),
    ],
)
def test_rejected_lookup_bindings_change_nothing(
    harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
    profile: KVEventProfile | None,
    start: int,
    num_bindings: int,
    match: str,
) -> None:
    """A rejected LOOKUP publishes no event and submits no prefetch."""
    tokens = _tokens(2)
    harness.seed_l2(tokens)
    server = _wired_server(harness, profile)
    published: list[Event] = []
    monkeypatch.setattr(harness.bus, "publish", published.append)
    storage = server.ctx.storage_manager
    calls = MagicMock()
    for name in ("submit_prefetch_task", "touch_cached_keys"):
        monkeypatch.setattr(storage, name, getattr(calls, name))
    key = replace(
        _lookup_key(tokens, "bad", start), event_bindings=_bindings(num_bindings)
    )

    with pytest.raises(InvalidRequestError, match=match):
        server.lookup.lookup(key, tp_size=1)
    assert published == []
    # No prefetch (the only read-lock path) or touch reached storage.
    assert calls.mock_calls == []
    assert server.ctx.session_manager.get("bad") is None


def test_unaligned_lookup_start_binds_from_its_first_chunk(harness: _Harness) -> None:
    """An engine-covered prefix that ends mid-chunk rounds down, as lookup does."""
    tokens = _tokens(3)
    harness.seed_l2(tokens)
    server = _wired_server(harness)
    events = server.events
    assert events is not None
    keys = _object_keys(tokens)

    server.lookup.lookup(_bound_key(tokens, "unaligned", CHUNK + 3), tp_size=1)
    assert server.lookup.wait_prefetch_status("unaligned", WAIT_SECONDS) == len(tokens)
    _flush(harness.bus)
    bindings = _bindings(3)
    assert [state and state[0] for state in map(events.get_store_binding, keys)] == [
        None,
        bindings[1],
        bindings[2],
    ]


def test_lookup_bindings_cover_every_rank_and_group(harness: _Harness) -> None:
    """A commit from any rank or object group retains its chunk's binding."""
    server = _wired_server(harness)
    events = server.events
    assert events is not None
    server.ctx.layout_desc_registry.register(
        MODEL,
        2,
        LAYOUT,
        chunk_size=CHUNK,
        hash_algorithm=HASH_ALGORITHM,
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, -1]),
        group_layout_descs={0: LAYOUT, 1: LAYOUT},
    )
    tokens = _tokens(2)
    key = replace(
        IPCCacheServerKey.from_token_ids(
            MODEL, 2, None, tokens, start=0, end=len(tokens), request_id="tp2"
        ),
        event_bindings=_bindings(2),
    )
    server.lookup.lookup(key, tp_size=2)
    assert server.lookup.wait_prefetch_status("tp2", WAIT_SECONDS) == 0
    group_1 = ipc_key_to_object_keys(
        key, _chunk_hashes(tokens), [1], DEFAULT_SHARD_REPLICATION_DESC
    )[0]
    rank_1 = [obj for obj in group_1 if obj.kv_rank == group_1[-1].kv_rank]
    assert len(rank_1) == 2
    harness.bus.publish(
        Event(EventType.L1_WRITE_FINISHED, metadata={"keys": rank_1, "l1_tag": "one"})
    )
    _flush(harness.bus)
    stride = CHUNK * TOKEN_STRIDE
    assert [events.get_store_binding(obj) for obj in rank_1] == [
        (binding, key.token_bytes[i * stride : (i + 1) * stride])
        for i, binding in enumerate(_bindings(2))
    ]


def test_lookup_hashed_with_another_chunk_size_offers_nothing(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-registration between the check and hashing drops the bindings."""
    server = _wired_server(harness)
    registry = server.ctx.layout_desc_registry
    monkeypatch.setattr(
        registry,
        "get_token_hasher",
        lambda model, world: TokenHasher(CHUNK + CHUNK // 2, HASH_ALGORITHM),
    )
    published: list[EventType] = []
    publish = harness.bus.publish

    def recording_publish(event: Event) -> None:
        published.append(event.event_type)
        publish(event)

    monkeypatch.setattr(harness.bus, "publish", recording_publish)
    # One complete chunk under either size, but not the same tokens.
    tokens = list(range(1, CHUNK + CHUNK // 2 + 1))
    key = replace(_lookup_key(tokens, "resized"), event_bindings=_bindings(1))
    server.lookup.lookup(key, tp_size=1)
    server.lookup.wait_prefetch_status("resized", WAIT_SECONDS)
    assert EventType.MP_LOOKUP_PREFETCH_START in published
    assert EventType.MP_LOOKUP_BINDINGS not in published


def test_lookup_racing_the_last_unregister_is_rejected_as_invalid(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scope that disappears during admission gives the typed rejection."""
    server = _wired_server(harness)

    def unregistered(model: str, world: int) -> int:
        raise ValueError("not registered")

    monkeypatch.setattr(server.ctx.layout_desc_registry, "get_chunk_size", unregistered)
    with pytest.raises(InvalidRequestError, match="chunk range"):
        server.lookup.lookup(_bound_key(_tokens(2), "gone"), tp_size=1)
