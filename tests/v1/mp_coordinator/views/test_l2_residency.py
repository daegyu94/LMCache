# SPDX-License-Identifier: Apache-2.0
"""L2Residency: chainable, deduplicated per-scope L2 chunk changes."""

# Third Party
import pytest

# First Party
from lmcache.v1.common.engine_dtype import KV_DTYPE_TAG_NAME, kv_dtype_tag_code
from lmcache.v1.distributed.api import ObjectKey, Tier, get_request_tags
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory
from lmcache.v1.mp_coordinator.views.l2_residency import (
    L2Residency,
    ResidencyChange,
    export_target,
)

CHUNK = 2
POOL = "pool:fs"


def _connector_tags(dtype: str = "bfloat16", **request_tags: str):
    """Identity tags as the vLLM MP connector stamps them on every key."""
    configs = {KV_DTYPE_TAG_NAME: kv_dtype_tag_code(dtype)}
    configs.update({f"lmcache.tag.{k}": v for k, v in request_tags.items()})
    return get_request_tags(configs)


BF16 = dict(_connector_tags())
MODELS = ({"model": "m", "tags": BF16}, {"model": "other", "tags": BF16})


def _h(i: int) -> bytes:
    return bytes([i]) * 4


def _key(
    i: int,
    world_size: int = 1,
    group: int = 0,
    model: str = "m",
    tags=BF16,
    cache_salt: str = "",
) -> ObjectKey:
    return ObjectKey(
        chunk_hash=_h(i),
        model_name=model,
        kv_rank=ObjectKey.ComputeKVRank(world_size, 0, world_size, 0),
        object_group_id=group,
        tags=tags,
        cache_salt=cache_salt,
    )


class _Registry:
    def get(self, cls):
        return KeyDirectory()


class _Coordinator:
    """Feeds each batch to the key directory and then the view, in the
    order coordinator ingest does, and reads through to the view."""

    def __init__(self, **kwargs) -> None:
        self.directory = KeyDirectory()
        self.view = L2Residency(self.directory, **kwargs)

    def consume(self, batch: CacheEventBatch) -> None:
        self.directory.consume(batch)
        self.view.consume(batch)

    def __getattr__(self, name: str):
        return getattr(self.view, name)


_seq = iter(range(1, 1_000_000))


def _store(
    *chunks: tuple[int, int, int | None],
    shared: bool = True,
    key=_key,
    backend: str = "fs",
    tier: Tier = Tier.L2,
    with_tokens: bool = True,
    instance_id: str = "node-a",
) -> CacheEventBatch:
    """chunks: (hash index, token offset, parent hash index or None)."""
    return CacheEventBatch(
        instance_id=instance_id,
        incarnation=1,
        seq=next(_seq),
        event_type=CacheEventType.STORE,
        tier=tier,
        backend=backend,
        shared=shared,
        entries=[
            CacheEventEntry(
                key=key(i).to_encoded_object_key(),
                size_bytes=1,
                token_ids=[i, i] if with_tokens else [],
                token_offset=offset,
                parent_hash_hex=_h(parent).hex() if parent is not None else "",
            )
            for i, offset, parent in chunks
        ],
    )


def _delete(
    *indices: int,
    key=_key,
    backend: str = "fs",
    shared: bool = True,
    instance_id: str = "node-a",
) -> CacheEventBatch:
    return CacheEventBatch(
        instance_id=instance_id,
        incarnation=1,
        seq=next(_seq),
        event_type=CacheEventType.DELETE,
        tier=Tier.L2,
        backend=backend,
        shared=shared,
        entries=[CacheEventEntry(key=key(i).to_encoded_object_key()) for i in indices],
    )


@pytest.fixture
def view() -> _Coordinator:
    return _Coordinator(chunk_size=CHUNK, models=MODELS)


def _changes(view: L2Residency, scope: str = POOL, after: int = 1):
    records, _, _ = view.read(scope, after)
    return [(r.change, r.chunk_hash) for r in records]


def _announced(view: L2Residency, scope: str = POOL):
    return [(r.model_name, r.chunk_hash) for r in view.snapshot(scope)[1]]


def test_off_by_default_derives_nothing():
    view = _Coordinator(chunk_size=CHUNK)
    view.consume(_store((1, 0, None)))
    assert view.scopes() == []


def test_restore_is_not_repeated_and_delete_withdraws(view):
    view.consume(_store((1, 0, None)))
    view.consume(_store((1, 0, None)))
    view.consume(_delete(1))
    view.consume(_delete(1))
    assert _changes(view) == [
        (ResidencyChange.STORED, _h(1)),
        (ResidencyChange.REMOVED, _h(1)),
    ]


def test_child_waits_for_its_parent(view):
    view.consume(_store((2, CHUNK, 1)))
    assert _changes(view) == []
    view.consume(_store((1, 0, None)))
    assert _changes(view) == [
        (ResidencyChange.STORED, _h(1)),
        (ResidencyChange.STORED, _h(2)),
    ]


def test_parent_removal_withdraws_descendants_until_it_returns(view):
    view.consume(_store((1, 0, None), (2, CHUNK, 1), (3, 2 * CHUNK, 2)))
    _, seq, _ = view.read(POOL, 1)
    view.consume(_delete(1))
    assert _changes(view, after=seq) == [
        (ResidencyChange.REMOVED, _h(1)),
        (ResidencyChange.REMOVED, _h(2)),
        (ResidencyChange.REMOVED, _h(3)),
    ]
    _, seq, _ = view.read(POOL, 1)
    view.consume(_store((1, 0, None)))
    assert _changes(view, after=seq) == [
        (ResidencyChange.STORED, _h(1)),
        (ResidencyChange.STORED, _h(2)),
        (ResidencyChange.STORED, _h(3)),
    ]


def test_unknown_lineage_is_skipped(view):
    view.consume(_store((1, CHUNK, None)))  # mid-sequence, parent unknown
    view.consume(_store((2, UNKNOWN_TOKEN_OFFSET, None)))
    assert _changes(view) == []
    assert view.stats()["skipped_unknown_lineage"] == 2


@pytest.mark.parametrize(
    "layout", [{"world_size": 2}, {"group": 1}], ids=["multi_rank", "object_group"]
)
def test_unsupported_layout_withdraws_the_model_everywhere(view, layout):
    view.consume(_store((1, 0, None), (2, CHUNK, 1)))
    view.consume(_store((1, 0, None), backend="nixl"))
    view.consume(_store((1, 0, None), key=lambda i: _key(i, model="other")))
    assert _announced(view, "pool:nixl") == [("m", _h(1))]
    _, seq, _ = view.read(POOL, 1)

    view.consume(_store((3, 0, None), key=lambda i: _key(i, **layout)))

    assert _changes(view, after=seq) == [
        (ResidencyChange.REMOVED, _h(2)),
        (ResidencyChange.REMOVED, _h(1)),
    ]
    assert _announced(view) == [("other", _h(1))]
    assert _announced(view, "pool:nixl") == []
    # Ignored from then on, whatever the layout.
    view.consume(_store((1, 0, None)))
    assert _announced(view) == [("other", _h(1))]
    assert view.stats()["unsupported_targets"] == 1


def test_two_models_with_the_same_tokens_are_separate(view):
    other = lambda i: _key(i, model="other")  # noqa: E731
    view.consume(_store((1, 0, None)))
    view.consume(_store((1, 0, None), key=other))
    assert sorted(_announced(view)) == [("m", _h(1)), ("other", _h(1))]
    view.consume(_delete(1, key=other))
    assert _announced(view) == [("m", _h(1))]


def _targets_announced(view: L2Residency):
    return sorted(
        ((r.model_name, r.tags), r.chunk_hash) for r in view.snapshot(POOL)[1]
    )


def test_connector_tagged_keys_export_only_under_their_exact_target():
    f16 = dict(_connector_tags("float16"))
    view = _Coordinator(
        chunk_size=CHUNK, models=["m", MODELS[0], {"model": "m", "tags": f16}]
    )
    view.consume(_store((1, 0, None)))
    view.consume(_store((1, 0, None), key=lambda i: _key(i, tags=f16)))
    view.consume(_store((1, 0, None), key=lambda i: _key(i, tags={})))
    # A request-level tag makes another namespace, exported only if listed.
    revision = lambda i: _key(i, tags=_connector_tags(revision="r2"))  # noqa: E731
    view.consume(_store((2, 0, None), key=revision))
    bf16_chunk = (("m", tuple(BF16.items())), _h(1))
    assert _targets_announced(view) == [
        (("m", ()), _h(1)),
        bf16_chunk,
        (("m", tuple(f16.items())), _h(1)),
    ]

    view.consume(_delete(1, key=lambda i: _key(i, tags=f16)))
    view.consume(_delete(1, key=lambda i: _key(i, tags={})))
    assert _targets_announced(view) == [bf16_chunk]


def test_salted_keys_are_skipped(view):
    view.consume(_store((1, 0, None), key=lambda i: _key(i, cache_salt="s")))
    assert view.scopes() == []
    assert view.stats()["skipped_salted"] == 1


def test_a_target_is_a_name_or_a_model_with_exact_tags():
    assert export_target("m") == export_target({"model": "m"}) == ("m", ())
    assert export_target({"model": "m", "tags": {"b": "2", "a": "1"}}) == (
        "m",
        (("a", "1"), ("b", "2")),
    )


@pytest.mark.parametrize(
    "models",
    [
        [],
        "m",
        [""],
        [{"tags": BF16}],
        [{"model": "m", "tags": {"kv_dtype": 16}}],
        [{"model": "m", "tags": ["kv_dtype"]}],
        [{"model": "m", "tag": BF16}],
    ],
)
def test_malformed_targets_are_rejected(models):
    config = MPCoordinatorConfig(
        health_check_interval=0.0, extra_config={"l2_residency": {"models": models}}
    )
    with pytest.raises(ValueError):
        L2Residency.from_config(config, _Registry())


def test_stores_from_several_servers_merge_and_any_delete_withdraws(view):
    view.consume(_store((1, 0, None)))
    view.consume(_store((1, 0, None), instance_id="node-b"))
    assert _changes(view) == [(ResidencyChange.STORED, _h(1))]
    # The pool holds one copy, so a server that never wrote it can evict it.
    view.consume(_delete(1, instance_id="node-c"))
    assert _changes(view) == [
        (ResidencyChange.STORED, _h(1)),
        (ResidencyChange.REMOVED, _h(1)),
    ]
    assert _announced(view) == []


def test_late_tokens_export_a_waiting_placement_as_rebuild_would():
    directory = KeyDirectory()
    live = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    batches = [
        _store((1, 0, None), with_tokens=False),
        # The L1 store brings the tokens and lineage the L2 store lacked.
        _store((1, 0, None), tier=Tier.L1, backend="dram"),
    ]
    for batch in batches:
        directory.consume(batch)
        live.consume(batch)
    assert _announced(live) == [("m", _h(1))]
    assert live.stats()["pending"] == 0

    rebuilt = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    rebuilt.rebuild()
    assert rebuilt.snapshot(POOL) == live.snapshot(POOL)


def test_directory_tokens_export_a_tokenless_l2_store_as_rebuild_would():
    directory = KeyDirectory()
    live = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    batches = [
        # The usual offload order: L1 with tokens, then L2 without them.
        _store((1, 0, None), tier=Tier.L1, backend="dram"),
        _store((1, 0, None), with_tokens=False),
    ]
    for batch in batches:
        directory.consume(batch)
        live.consume(batch)
    assert _announced(live) == [("m", _h(1))]

    rebuilt = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    rebuilt.rebuild()
    assert rebuilt.snapshot(POOL) == live.snapshot(POOL)


def test_partial_chunks_are_skipped_not_kept_waiting():
    view = _Coordinator(chunk_size=CHUNK + 1, models=MODELS)
    view.consume(_store((1, 0, None)))
    assert _announced(view) == []
    assert view.stats()["pending"] == 0
    assert view.stats()["skipped_no_full_tokens"] == 1


def test_unlisted_models_are_not_tracked():
    view = _Coordinator(chunk_size=CHUNK, models=[MODELS[1]])
    view.consume(_store((1, 0, None)))
    view.consume(_store((2, 0, None), key=lambda i: _key(i, group=1)))
    assert view.scopes() == []
    assert view.stats()["unsupported_targets"] == 0


def test_only_shared_l2_is_exported(view):
    view.consume(_store((1, 0, None), shared=False))
    assert view.scopes() == []
    view.consume(_store((1, 0, None)))
    view.consume(_store((2, 0, None), backend="nixl"))
    assert view.scopes() == ["pool:fs", "pool:nixl"]
    # A server-private delete of the same key leaves the pool's copy.
    view.consume(_delete(1, shared=False))
    assert _announced(view) == [("m", _h(1))]


def test_snapshot_is_parent_first_and_matches_the_cut(view):
    view.consume(_store((3, 2 * CHUNK, 2), (2, CHUNK, 1), (1, 0, None)))
    view.consume(_store((9, CHUNK, 8)))  # parked: parent never stored
    seq, records = view.snapshot(POOL)
    _, live_seq, _ = view.read(POOL, 1)
    assert seq == live_seq
    order = [r.chunk_hash for r in records]
    assert order == [_h(1), _h(2), _h(3)]
    assert records[1].parent_hash == _h(1)


def test_empty_scope_starts_at_sequence_one(view):
    assert view.read(POOL, 0) == ([], 1, False)
    assert view.snapshot(POOL) == (1, [])


def test_reader_behind_the_log_gets_what_is_retained_and_is_told_to_resync():
    view = _Coordinator(chunk_size=CHUNK, models=MODELS, log_size=2)
    view.consume(_store((1, 0, None), (2, CHUNK, 1), (3, 2 * CHUNK, 2)))
    records, seq, lost = view.read(POOL, 1)
    assert lost
    assert [(r.seq, r.chunk_hash) for r in records] == [(3, _h(2)), (4, _h(3))]
    assert view.read(POOL, seq - 2)[2] is False
    assert view.read(POOL, seq) == ([], seq, False)


def test_first_read_from_zero_is_not_lost(view):
    view.consume(_store((1, 0, None)))
    records, seq, lost = view.read(POOL, 0)
    assert not lost
    assert [r.seq for r in records] == [seq] == [2]


def test_log_size_must_be_positive():
    with pytest.raises(ValueError, match="log_size"):
        _Coordinator(chunk_size=CHUNK, models=MODELS, log_size=0)


def test_rebuild_announces_restored_directory_placements():
    directory = KeyDirectory()
    directory.consume(_store((2, CHUNK, 1)))
    directory.consume(_store((1, 0, None)))
    directory.consume(_store((3, 0, None), shared=False, backend="nixl"))
    view = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    view.rebuild()
    _, records = view.snapshot(POOL)
    assert [r.chunk_hash for r in records] == [_h(1), _h(2)]
    assert view.scopes() == [POOL]


def test_rebuild_ignores_private_placements_as_live_ingest_does():
    directory = KeyDirectory()
    live = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    for batch in (
        _store((1, 0, None)),
        # A private store with an unsupported layout must not withdraw the
        # target, live or rebuilt.
        _store((2, 0, None), shared=False, key=lambda i: _key(i, group=1)),
    ):
        directory.consume(batch)
        live.consume(batch)
    rebuilt = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    rebuilt.rebuild()
    assert rebuilt.snapshot(POOL) == live.snapshot(POOL)
    assert [r.chunk_hash for r in rebuilt.snapshot(POOL)[1]] == [_h(1)]


def test_rebuild_marks_unsupported_targets():
    directory = KeyDirectory()
    directory.consume(_store((1, 0, None)))
    directory.consume(_store((2, 0, None), key=lambda i: _key(i, group=1)))
    view = L2Residency(directory, chunk_size=CHUNK, models=MODELS)
    view.rebuild()
    assert _announced(view) == []
    assert view.stats()["unsupported_targets"] == 1


def test_tokens_the_directory_rejects_are_not_exported():
    coordinator = _Coordinator(chunk_size=CHUNK, models=MODELS)
    batch = _store((1, 0, None))
    entry = batch.entries[0]
    bad = CacheEventBatch(
        instance_id=batch.instance_id,
        incarnation=batch.incarnation,
        seq=next(_seq),
        event_type=batch.event_type,
        tier=batch.tier,
        backend=batch.backend,
        shared=batch.shared,
        entries=[
            CacheEventEntry(
                key=entry.key, size_bytes=1, token_ids=[1, 2**64], token_offset=0
            )
        ],
    )
    coordinator.consume(bad)
    assert _announced(coordinator) == []
    assert coordinator.stats()["pending"] == 1


def test_key_directory_consumes_each_batch_before_this_view():
    """L2Residency reads tokens and lineage from the key directory, which
    must already have applied the batch."""
    config = MPCoordinatorConfig(
        health_check_interval=0.0,
        extra_config={"l2_residency": {"models": ["m"]}},
    )
    order = list(create_app(config).state.ctx.event_broadcaster.stats())
    assert order.index("KeyDirectory") < order.index("L2Residency"), (
        "L2Residency must be registered after KeyDirectory; consumers run "
        f"in registration order (views sorted by class name), got {order}"
    )
