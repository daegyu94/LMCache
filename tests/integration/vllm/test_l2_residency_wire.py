# SPDX-License-Identifier: Apache-2.0
"""L2ResidencyPublisher with the vLLM encoder, driven through its ZMQ wire
contract and decoded with vLLM's own KV-event decoder."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
import asyncio
import threading

# Third Party
import msgspec
import pytest

pytest.importorskip("vllm")
zmq = pytest.importorskip("zmq")

# Third Party
from vllm.distributed.kv_events import (  # noqa: E402
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventBatch,
)

# First Party
from lmcache.integration.vllm.l2_residency_wire import (  # noqa: E402
    encode_kv_event_batch,
)
from lmcache.v1.common.engine_dtype import (  # noqa: E402
    KV_DTYPE_TAG_NAME,
    kv_dtype_tag_code,
)
from lmcache.v1.distributed.api import ObjectKey, Tier, get_request_tags  # noqa: E402
from lmcache.v1.mp_coordinator.api import (  # noqa: E402
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.controllers.l2_residency_publisher import (  # noqa: E402
    L2ResidencyPublisher,
)
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory  # noqa: E402
from lmcache.v1.mp_coordinator.views.l2_residency import L2Residency  # noqa: E402

CHUNK = 4
BLOCK = 2
SCOPE = "pool:fs"
# Identity tags as the vLLM MP connector stamps them on every key.
BF16 = dict(get_request_tags({KV_DTYPE_TAG_NAME: kv_dtype_tag_code("bfloat16")}))
F16 = dict(get_request_tags({KV_DTYPE_TAG_NAME: kv_dtype_tag_code("float16")}))
MODELS = (
    {"model": "m", "tags": BF16},
    {"model": "m", "tags": F16},
    {"model": "other", "tags": BF16},
)
_DECODER = msgspec.msgpack.Decoder(KVEventBatch)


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


def _h(i: int) -> bytes:
    return i.to_bytes(4, "big")


def _tokens(i: int) -> list[int]:
    return [i] * CHUNK


def _key(i: int, model: str = "m", group: int = 0, tags=BF16) -> ObjectKey:
    return ObjectKey(
        chunk_hash=_h(i),
        model_name=model,
        kv_rank=ObjectKey.ComputeKVRank(1, 0, 1, 0),
        object_group_id=group,
        tags=tags,
    )


def _store(*chunks, model="m", backend="fs", group=0, tags=BF16) -> CacheEventBatch:
    """chunks: (hash index, chunk position, parent index or None, tokens)."""
    return CacheEventBatch(
        instance_id="a",
        incarnation=1,
        seq=next(_seq),
        event_type=CacheEventType.STORE,
        tier=Tier.L2,
        backend=backend,
        shared=True,
        entries=[
            CacheEventEntry(
                key=_key(i, model, group, tags).to_encoded_object_key(),
                size_bytes=1,
                token_ids=tokens,
                token_offset=pos * CHUNK,
                parent_hash_hex=_h(parent).hex() if parent is not None else "",
            )
            for i, pos, parent, tokens in chunks
        ],
    )


def _delete(i: int, model="m", backend="fs", tags=BF16) -> CacheEventBatch:
    return CacheEventBatch(
        instance_id="a",
        incarnation=1,
        seq=next(_seq),
        event_type=CacheEventType.DELETE,
        tier=Tier.L2,
        backend=backend,
        shared=True,
        entries=[
            CacheEventEntry(key=_key(i, model, tags=tags).to_encoded_object_key())
        ],
    )


def _settings(tmp_path, **overrides):
    stream = {
        "model": "m",
        "tags": BF16,
        "pub": f"ipc://{tmp_path}/pub",
        "snapshot": f"ipc://{tmp_path}/snap",
    }
    return {
        "block_size": BLOCK,
        "heartbeat_seconds": 0.02,
        "publishers": {SCOPE: stream},
        **overrides,
    }


class _Reader:
    """A subscriber that applies live batches and snapshots like a router."""

    def __init__(self, ctx, settings) -> None:
        stream = settings["publishers"][SCOPE]
        self.sub = ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.setsockopt(zmq.RCVTIMEO, 5000)
        self.sub.connect(stream["pub"])
        self.req = ctx.socket(zmq.REQ)
        self.req.setsockopt(zmq.RCVTIMEO, 5000)
        self.req.connect(stream["snapshot"])
        self.publisher_id: bytes | None = None
        self.topic_model = stream.get("topic_model", stream["model"])

    def recv(self) -> tuple[int, list, bytes]:
        topic, seq, payload = self.sub.recv_multipart()
        assert topic == f"kv@{SCOPE}@{self.topic_model}".encode()
        events = _DECODER.decode(payload).events
        return int.from_bytes(seq, "big"), events, msgspec.msgpack.decode(payload)[3]

    def until(self, seq: int) -> list:
        """Events of every live batch up to the one at ``seq``."""
        events = []
        while True:
            got, batch, self.publisher_id = self.recv()
            events += batch
            if got >= seq:
                return events

    def snapshot(self) -> tuple[int, bytes, list]:
        self.req.send(b"snapshot")
        cut, publisher_id, *batches = self.req.recv_multipart()
        events = [e for b in batches for e in _DECODER.decode(b).events]
        assert isinstance(events[0], AllBlocksCleared)
        return int.from_bytes(cut, "big", signed=True), publisher_id, events[1:]


@contextmanager
def _running(residency, settings) -> Iterator[_Reader]:
    publisher = L2ResidencyPublisher(residency.view, settings, encode_kv_event_batch)
    started, stop = threading.Event(), threading.Event()

    async def serve():
        async with publisher.run(runtime=None):  # type: ignore[arg-type]
            started.set()
            await asyncio.to_thread(stop.wait)

    thread = threading.Thread(target=asyncio.run, args=(serve(),))
    thread.start()
    assert started.wait(5)
    ctx = zmq.Context()
    try:
        reader = _Reader(ctx, settings)
        # Joined once the heartbeat arrives.
        reader.publisher_id = reader.recv()[2]
        yield reader
    finally:
        stop.set()
        thread.join(5)
        ctx.destroy(linger=0)


def _seq_of(residency: L2Residency) -> int:
    return residency.read(SCOPE, 1 << 62)[1]


def _blocks(events) -> dict[int, int | None]:
    """Block hash -> parent block hash after applying ``events`` in order."""
    held: dict[int, int | None] = {}
    for event in events:
        if isinstance(event, BlockStored):
            parent = event.parent_block_hash
            for h in event.block_hashes:
                held[h] = parent
                parent = h
        elif isinstance(event, BlockRemoved):
            for h in event.block_hashes:
                del held[h]
    return held


@pytest.fixture
def residency() -> _Coordinator:
    return _Coordinator(chunk_size=CHUNK, models=MODELS)


def test_configured_medium_is_on_snapshot_and_live_events(residency, tmp_path):
    residency.consume(_store((1, 0, None, _tokens(1))))
    with _running(residency, _settings(tmp_path, medium="SHARED")) as reader:
        _, _, snap = reader.snapshot()
        residency.consume(_store((2, 1, 1, _tokens(2))))
        live = reader.until(_seq_of(residency))
    assert snap and live
    assert {e.medium for e in snap} == {e.medium for e in live} == {"SHARED"}


def test_snapshot_then_live_chain_onto_the_parent(residency, tmp_path):
    residency.consume(_store((1, 0, None, _tokens(1))))
    with _running(residency, _settings(tmp_path)) as reader:
        cut, publisher_id, snap = reader.snapshot()
        residency.consume(_store((2, 1, 1, _tokens(2))))
        live = reader.until(_seq_of(residency))

    assert cut == 2
    assert reader.publisher_id == publisher_id
    [root] = snap
    assert root.parent_block_hash is None and len(root.block_hashes) == 2
    assert root.medium == "SHARED_STORAGE" and root.block_size == BLOCK
    [child] = live
    assert child.parent_block_hash == root.block_hashes[-1]
    assert child.token_ids == _tokens(2)


def test_siblings_share_leading_blocks_until_the_last_holder_goes(residency, tmp_path):
    shared, a, b = [7, 7], [1, 1], [2, 2]
    with _running(residency, _settings(tmp_path)) as reader:
        residency.consume(_store((1, 0, None, shared + a), (2, 0, None, shared + b)))
        stored = reader.until(_seq_of(residency))
        residency.consume(_delete(1))
        removed = reader.until(_seq_of(residency))
        _, _, snap = reader.snapshot()

    first, second = stored
    assert len(first.block_hashes) == 2
    # Only the differing block is new, chained onto the shared one.
    assert second.block_hashes != first.block_hashes[1:]
    assert len(second.block_hashes) == 1
    assert second.parent_block_hash == first.block_hashes[0]
    assert second.token_ids == b
    [gone] = removed
    held = _blocks(stored)
    assert len(gone.block_hashes) == 1
    remaining = _blocks([*stored, gone])
    assert first.block_hashes[0] in remaining
    assert len(remaining) == len(held) - 1
    # The snapshot holds exactly what the live stream left.
    assert _blocks(snap) == remaining


def test_other_targets_and_other_backends_do_not_withdraw(residency, tmp_path):
    with _running(residency, _settings(tmp_path)) as reader:
        residency.consume(_store((1, 0, None, _tokens(1))))
        residency.consume(_store((1, 0, None, _tokens(1)), model="other"))
        residency.consume(_store((1, 0, None, _tokens(1)), tags=F16))
        residency.consume(_store((1, 0, None, _tokens(1)), backend="fs2"))
        residency.consume(_delete(1, model="other"))
        residency.consume(_delete(1, tags=F16))
        residency.consume(_delete(1, backend="fs2"))
        events = reader.until(_seq_of(residency))
        _, _, snap = reader.snapshot()

    assert [type(e) for e in events] == [BlockStored]
    assert _blocks(snap) == _blocks(events)


def test_unsupported_model_is_withdrawn(residency, tmp_path):
    with _running(residency, _settings(tmp_path)) as reader:
        residency.consume(_store((1, 0, None, _tokens(1)), (2, 1, 1, _tokens(2))))
        before = reader.until(_seq_of(residency))
        residency.consume(_store((3, 0, None, _tokens(3)), group=1))
        after = reader.until(_seq_of(residency))
        _, _, snap = reader.snapshot()

    assert len(_blocks(before)) == 4
    assert _blocks(before + after) == {} and snap == []
    assert residency.stats()["unsupported_targets"] == 1


def test_falling_behind_the_log_restarts_under_a_new_publisher_id(tmp_path):
    residency = _Coordinator(chunk_size=CHUNK, models=MODELS, log_size=2)
    with _running(residency, _settings(tmp_path)) as reader:
        reader.until(_seq_of(residency))
        old_id = reader.publisher_id
        # One batch, so the publisher cannot read between its records.
        residency.consume(
            _store(
                *[(i, i - 1, i - 1 if i > 1 else None, _tokens(i)) for i in (1, 2, 3)]
            )
        )
        reader.until(_seq_of(residency))
        cut, snap_id, snap = reader.snapshot()
        residency.consume(_store((4, 3, 3, _tokens(4))))
        live = reader.until(_seq_of(residency))

    assert reader.publisher_id == snap_id != old_id
    assert len(_blocks(snap)) == 6
    # After the restart the stream continues from the snapshot's state.
    [child] = live
    assert child.parent_block_hash in _blocks(snap)
    assert cut < _seq_of(residency)


def test_restart_reloads_from_the_new_publisher(residency, tmp_path):
    residency.consume(_store((1, 0, None, _tokens(1))))
    with _running(residency, _settings(tmp_path)) as reader:
        _, first_id, first = reader.snapshot()
    with _running(residency, _settings(tmp_path)) as reader:
        _, second_id, second = reader.snapshot()
    assert first_id != second_id
    assert len(_blocks(first)) == 2 and _blocks(first) == _blocks(second)


def test_bind_failure_fails_startup_and_releases_sockets(residency, tmp_path):
    ctx = zmq.Context()
    free = ctx.socket(zmq.PUB)
    free.bind("tcp://127.0.0.1:*")
    pub_endpoint = free.getsockopt_string(zmq.LAST_ENDPOINT)
    free.close(linger=0)
    taken = ctx.socket(zmq.REP)
    taken.bind("tcp://127.0.0.1:*")
    settings = _settings(tmp_path)
    stream = settings["publishers"][SCOPE]
    stream["pub"] = pub_endpoint
    stream["snapshot"] = taken.getsockopt_string(zmq.LAST_ENDPOINT)
    publisher = L2ResidencyPublisher(residency.view, settings, encode_kv_event_batch)

    async def start():
        async with publisher.run(runtime=None):  # type: ignore[arg-type]
            pass

    try:
        with pytest.raises(zmq.ZMQError):
            asyncio.run(start())
    finally:
        ctx.destroy(linger=0)
    # The PUB endpoint bound before the failure was released.
    stream["snapshot"] = f"ipc://{tmp_path}/snap"
    with _running(residency, settings):
        pass


def _fail_once(monkeypatch, error: bool) -> None:
    """Make the next live batch carrying events fail to send (``error``)
    or vanish on the way, as a dropped frame would."""
    send = zmq.Socket.send_multipart
    armed = [True]

    def flaky(socket, frames, *args, **kwargs):
        if (
            armed[0]
            and frames[0].startswith(b"kv@")
            and _DECODER.decode(frames[2]).events
        ):
            armed[0] = False
            if error:
                raise zmq.ZMQError(zmq.EAGAIN)
            return None
        return send(socket, frames, *args, **kwargs)

    monkeypatch.setattr(zmq.Socket, "send_multipart", flaky)


def test_heartbeat_resends_a_lost_final_batch(residency, tmp_path, monkeypatch):
    residency.consume(_store((1, 0, None, _tokens(1))))
    with _running(residency, _settings(tmp_path)) as reader:
        _, _, snap = reader.snapshot()
        _fail_once(monkeypatch, error=False)
        residency.consume(_delete(1))
        # Only the heartbeat can deliver the dropped DELETE.
        events = reader.until(_seq_of(residency))
    assert _blocks([*snap, *events]) == {}


def test_send_failure_restarts_the_stream(residency, tmp_path, monkeypatch):
    with _running(residency, _settings(tmp_path)) as reader:
        old_id = reader.publisher_id
        _fail_once(monkeypatch, error=True)
        residency.consume(_store((1, 0, None, _tokens(1))))
        reader.until(_seq_of(residency))
        cut, snap_id, snap = reader.snapshot()
        residency.consume(_delete(1))
        live = reader.until(_seq_of(residency))

    assert reader.publisher_id == snap_id != old_id
    # The failed store is counted once: its removal drops every block.
    assert _blocks([*snap, *live]) == {} and len(_blocks(snap)) == 2


def test_a_failing_stream_restarts_without_stopping_the_worker(
    residency, tmp_path, monkeypatch
):
    read = L2Residency.read
    failed = []

    def fail_once(view, scope, after_seq):
        publisher = threading.current_thread() is not threading.main_thread()
        if publisher and not failed:
            failed.append(scope)
            raise RuntimeError("injected")
        return read(view, scope, after_seq)

    with _running(residency, _settings(tmp_path)) as reader:
        old_id = reader.publisher_id
        monkeypatch.setattr(L2Residency, "read", fail_once)
        residency.consume(_store((1, 0, None, _tokens(1))))
        reader.until(_seq_of(residency))
        _, snap_id, snap = reader.snapshot()
        residency.consume(_delete(1))
        live = reader.until(_seq_of(residency))

    assert failed == [SCOPE]
    assert reader.publisher_id == snap_id != old_id
    assert len(_blocks(snap)) == 2 and _blocks([*snap, *live]) == {}


def test_a_failed_snapshot_reply_does_not_block_later_readers(
    residency, tmp_path, monkeypatch
):
    snapshot = L2Residency.snapshot
    failed = []

    def fail_once(view, scope):
        if not failed:
            failed.append(scope)
            raise RuntimeError("injected")
        return snapshot(view, scope)

    with _running(residency, _settings(tmp_path)) as reader:
        residency.consume(_store((1, 0, None, _tokens(1))))
        reader.until(_seq_of(residency))
        monkeypatch.setattr(L2Residency, "snapshot", fail_once)
        reader.req.send(b"snapshot")
        assert reader.req.recv_multipart() == [b""]
        _, _, snap = reader.snapshot()

    assert failed == [SCOPE]
    assert len(_blocks(snap)) == 2


def test_stream_carries_only_its_exact_tag_set(residency, tmp_path):
    settings = _settings(tmp_path)
    settings["publishers"][SCOPE]["tags"] = F16
    with _running(residency, settings) as reader:
        residency.consume(_store((1, 0, None, _tokens(1))))
        residency.consume(_store((2, 0, None, _tokens(2)), tags=F16))
        events = reader.until(_seq_of(residency))
        _, _, snap = reader.snapshot()
    assert [e.token_ids for e in events] == [_tokens(2)]
    assert _blocks(snap) == _blocks(events)


def test_topic_names_the_served_model_while_records_follow_the_key_model(
    residency, tmp_path
):
    settings = _settings(tmp_path)
    settings["publishers"][SCOPE]["topic_model"] = "served/m"
    with _running(residency, settings) as reader:
        residency.consume(_store((1, 0, None, _tokens(1))))
        residency.consume(_store((2, 0, None, _tokens(2)), model="other"))
        events = reader.until(_seq_of(residency))
    # recv() checked every topic against "served/m".
    assert [e.token_ids for e in events] == [_tokens(1)]


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"block_size": 0}, "block_size"),
        ({"block_size": 3}, "block_size"),
        ({"heartbeat_seconds": 0}, "heartbeat_seconds"),
        ({"medium": ""}, "medium"),
        ({"medium": " "}, "medium"),
        ({"medium": None}, "medium"),
        ({"mediums": {"pool": "SHARED"}}, "mediums"),
        ({"block_size": 4.5}, "block_size"),
        ({"heartbeat_seconds": float("nan")}, "heartbeat_seconds"),
        ({"heartbeat_seconds": "1"}, "heartbeat_seconds"),
        (
            {"publishers": {"pool:fs ": {"model": "m", "pub": "a", "snapshot": "b"}}},
            "pool:<backend>",
        ),
        (
            {"publishers": {7: {"model": "m", "pub": "a", "snapshot": "b"}}},
            "pool:<backend>",
        ),
        (
            {
                "publishers": {
                    "pool:fs": {
                        "model": "m",
                        "pub": "a",
                        "snapshot": "b",
                        "topic_model": None,
                    }
                }
            },
            "topic_model",
        ),
        (
            {"publishers": {"pool: ": {"model": "m", "pub": "a", "snapshot": "b"}}},
            "pool:<backend>",
        ),
        (
            {"publishers": {"node:a": {"model": "m", "pub": "a", "snapshot": "b"}}},
            "pool:<backend>",
        ),
        (
            {"publishers": {"pool:": {"model": "m", "pub": "a", "snapshot": "b"}}},
            "scope",
        ),
        ({"publishers": {"pool:fs": {"model": "m", "pub": "a"}}}, "snapshot"),
        (
            {
                "publishers": {
                    "pool:fs": {
                        "model": "m",
                        "pub": "a",
                        "snapshot": "b",
                        "topic_model": "",
                    }
                }
            },
            "topic_model",
        ),
        (
            # The connector tags every key: an untagged stream is unlisted.
            {"publishers": {"pool:fs": {"model": "m", "pub": "a", "snapshot": "b"}}},
            "does not list",
        ),
        (
            {
                "publishers": {
                    "pool:fs": {
                        "model": "m",
                        "tags": {**BF16, "revision": "r2"},
                        "pub": "a",
                        "snapshot": "b",
                    }
                }
            },
            "does not list",
        ),
        (
            {
                "publishers": {
                    "pool:fs": {
                        "model": "m",
                        "tags": ["kv_dtype"],
                        "pub": "a",
                        "snapshot": "b",
                    }
                }
            },
            "model name or",
        ),
        (
            {
                "publishers": {
                    "pool:fs": {
                        "model": "m",
                        "tags": {**BF16, "lora": "a1"},
                        "pub": "a",
                        "snapshot": "b",
                    }
                }
            },
            "LoRA",
        ),
    ],
)
def test_invalid_settings_are_rejected(residency, tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        L2ResidencyPublisher(
            residency.view, _settings(tmp_path, **overrides), encode_kv_event_batch
        )


def test_block_size_is_required(residency, tmp_path):
    settings = _settings(tmp_path)
    del settings["block_size"]
    with pytest.raises(ValueError, match="block_size"):
        L2ResidencyPublisher(residency.view, settings, encode_kv_event_batch)


def test_reader_with_request_correlation_gets_its_snapshot(residency, tmp_path):
    settings = _settings(tmp_path)
    with _running(residency, settings):
        ctx = zmq.Context()
        req = ctx.socket(zmq.REQ)
        req.setsockopt(zmq.REQ_CORRELATE, 1)
        req.setsockopt(zmq.REQ_RELAXED, 1)
        req.setsockopt(zmq.RCVTIMEO, 5000)
        req.connect(settings["publishers"][SCOPE]["snapshot"])
        req.send(b"other")
        assert req.recv_multipart() == [b""]
        req.send(b"snapshot")
        cut, publisher_id, *payloads = req.recv_multipart()
        ctx.destroy(linger=0)
    events = _DECODER.decode(payloads[0]).events
    assert isinstance(events[0], AllBlocksCleared) and len(publisher_id) == 16


@pytest.mark.parametrize("stores", [0, 1022, 1023, 1024])
def test_snapshot_payloads_hold_at_most_the_batch_limit(residency, tmp_path, stores):
    if stores:
        residency.consume(
            _store(*((i + 1, 0, None, _tokens(i + 1)) for i in range(stores)))
        )
    with _running(residency, _settings(tmp_path)) as reader:
        reader.req.send(b"snapshot")
        _, _, *payloads = reader.req.recv_multipart()
    batches = [_DECODER.decode(p).events for p in payloads]
    assert all(len(b) <= 1024 for b in batches)
    assert isinstance(batches[0][0], AllBlocksCleared)
    assert sum(len(b) for b in batches) == 1 + stores
