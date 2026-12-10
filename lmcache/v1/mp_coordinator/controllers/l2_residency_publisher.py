# SPDX-License-Identifier: Apache-2.0
"""Publish the coordinator's shared-pool L2 residency as KV block events.

A router that already indexes engine KV events can then score a fleet-shared
L2 pool without an LMCache client. This controller keeps the streams
engine-agnostic: it turns residency into :class:`CacheStoreEvent` and
:class:`CacheRemoveEvent` blocks and hands each batch to the encoder in
``MPCoordinatorConfig.l2_residency_encoder``, which turns it into the
payload a router reads. Engine wire formats belong in
``lmcache.integration``, which the coordinator does not import, so the
caller supplies the encoder (``lmcache coordinator --l2-residency-wire
vllm`` passes the vLLM one).

One stream per configured pool scope and export target: a PUB socket with
live framing ``(topic, seq, payload)`` on topic
``kv@<scope>@<topic_model>`` and a ROUTER socket answering a REQ
``"snapshot"`` with ``(cut, publisher_id, payload...)``. Every payload
carries ``publisher_id`` so a reader detects a new publisher and reloads;
the first snapshot payload starts by clearing the reader's blocks.

Off unless ``publishers`` is configured::

    extra_config = {
        "l2_residency": {
            # Read by the L2Residency view: export targets, the LMCache key
            # model name plus the exact identity tags of its keys.
            "models": [{"model": "/models/Qwen3-8B", "tags": {"kv_dtype": "bf16"}}],
            "block_size": 16,  # required: the router's block size
            "heartbeat_seconds": 1.0,
            "medium": "SHARED",  # optional, default SHARED_STORAGE
            "publishers": {
                "pool:fs": {
                    "model": "/models/Qwen3-8B",
                    "tags": {"kv_dtype": "bf16"},  # default {}: untagged keys
                    "topic_model": "Qwen/Qwen3-8B",  # optional
                    "pub": "tcp://127.0.0.1:5600",
                    "snapshot": "tcp://127.0.0.1:5601",
                },
            },
        },
    }

Both sockets are unauthenticated and carry prompt token ids; bind them to
loopback or an isolated network. A reader needs the snapshot exchange
above (cut, publisher id) to recover, not only the live framing.

``publishers`` is keyed by pool scope (``pool:<backend>``, see the view),
so each pool is published for one target; a pool several targets share
needs one coordinator per target.
``model`` and ``tags`` select one of the view's targets exactly: the
LMCache key model name, which is the engine's model path, and the key's
identity tags without the ``lmcache.tag.`` request prefix. The vLLM MP
connector tags every key with ``kv_dtype`` (the KV cache dtype, ``bf16``
for a bfloat16 model with ``kv_cache_dtype=auto``), so its streams need
that tag; keys of the same model with other tags are another namespace
and never appear on the stream. LoRA keys (tag ``lora``) are refused:
the stream carries no adapter id. ``topic_model`` (default ``model``) is the
served model name the router hashes request keys with, and goes only into
the topic. When the two differ, a topic carrying the path would make every L2
block miss.

Blocks: a chunk is split into ``block_size`` blocks, which must equal the
block size the consumer indexes (llm-d and Dynamo match whole blocks of
their own size, so a mismatch credits nothing or, worse, lets one
chunk's removal drop blocks a sibling chunk still holds). Each block's hash
chains the previous block's hash with the block's tokens, as vLLM's
prefix hashes do, starting from the parent chunk's last block, so chunks
that share leading tokens share those blocks. These hashes are not the
engine's: L2 blocks chain among themselves, not onto GPU blocks. A block
is announced when the first chunk holding it is, and removed when the
last one goes.

Supported models and recovery follow :mod:`L2Residency
<lmcache.v1.mp_coordinator.views.l2_residency>`. A stream starts at the
view's snapshot under a new random ``publisher_id``, which makes every
reader reload; it starts over the same way if it falls behind the view's
change log, fails to send a batch or fails in any other way, since its
block references may no longer match what readers applied. An idle stream
re-sends its last batch as the heartbeat, so a reader that lost that batch
still gets it.

Known trade-off: residency is per chunk, but a router credits per block.
A prompt that shares only the first blocks of a stored chunk is credited
with them although LMCache loads whole chunks, so a router can over-credit
by less than one chunk per prompt.
"""

# Standard
from collections import Counter
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast
import hashlib
import math
import os
import threading
import time

# Third Party
import msgspec
import zmq

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import (
    CacheEvent,
    CacheRemoveEvent,
    CacheStoreEvent,
    KVEventEncoder,
)
from lmcache.v1.mp_coordinator.controllers.base import Controller, ControllerRuntime
from lmcache.v1.mp_coordinator.views.l2_residency import (
    ExportTarget,
    L2Residency,
    L2ResidencyRecord,
    ResidencyChange,
    export_target,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
    from lmcache.v1.mp_coordinator.discovery import Registry
    from lmcache.v1.mp_coordinator.views.base import View

logger = init_logger(__name__)

_CONFIG_KEY = "l2_residency"
_POLL_SECONDS = 0.02
_SNAPSHOT_EVENTS_PER_BATCH = 1024
# Routers read the medium as the device tier the blocks live in.
_DEFAULT_MEDIUM = "SHARED_STORAGE"
_STREAM_FIELDS = ("model", "pub", "snapshot")


def _chain(parent: int | None, token_ids: Sequence[int], block_size: int) -> list[int]:
    """Return signed 64-bit hashes of ``token_ids``'s blocks, each chained
    to the one before, the first to ``parent``."""
    hashes = []
    for start in range(0, len(token_ids), block_size):
        seed = b"" if parent is None else parent.to_bytes(8, "big", signed=True)
        block = msgspec.msgpack.encode(list(token_ids[start : start + block_size]))
        digest = hashlib.blake2b(seed + block, digest_size=8).digest()
        parent = int.from_bytes(digest, "big", signed=True)
        hashes.append(parent)
    return hashes


class _Blocks:
    """One stream's announced chunks as reference-counted blocks."""

    def __init__(self, block_size: int, medium: str) -> None:
        self._block_size = block_size
        self._medium = medium
        self._chunks: dict[bytes, list[int]] = {}
        self._refs: Counter[int] = Counter()

    def apply(self, record: L2ResidencyRecord) -> CacheEvent | None:
        """Apply one record; return the event for blocks it adds or drops."""
        if record.change == ResidencyChange.REMOVED:
            hashes = self._chunks.pop(record.chunk_hash)
            self._refs.subtract(hashes)
            gone = [h for h in hashes if self._refs[h] <= 0]
            for h in gone:
                del self._refs[h]
            return (
                CacheRemoveEvent(block_hashes=list(gone), medium=self._medium)
                if gone
                else None
            )
        # The view announces a chunk only after its parent.
        parent = (
            self._chunks[record.parent_hash][-1]
            if record.parent_hash is not None
            else None
        )
        hashes = _chain(parent, record.token_ids, self._block_size)
        self._chunks[record.chunk_hash] = hashes
        # Shared blocks are a prefix: a block's hash covers all before it.
        new = next((i for i, h in enumerate(hashes) if not self._refs[h]), len(hashes))
        self._refs.update(hashes)
        if new == len(hashes):
            return None
        return CacheStoreEvent(
            block_hashes=list(hashes[new:]),
            parent_block_hash=hashes[new - 1] if new else parent,
            token_ids=list(record.token_ids[new * self._block_size :]),
            block_size=self._block_size,
            lora_id=None,
            medium=self._medium,
            lora_name=None,
        )


@dataclass
class _Stream:
    scope: str
    target: ExportTarget
    topic: bytes
    medium: str
    pub: zmq.Socket
    snapshot: zmq.Socket
    blocks: _Blocks
    # Random per stream start: a reader seeing a new id reloads.
    publisher_id: bytes = field(default_factory=lambda: os.urandom(16))
    # None until the stream starts at the view's snapshot.
    sent_seq: int | None = None
    last_frames: tuple[bytes, bytes, bytes] | None = None
    last_send: float = 0.0


class L2ResidencyPublisher(Controller):
    """Serves each configured scope's L2 residency as a KV block event stream.

    Built with every coordinator, like other in-tree controllers; it does
    nothing unless ``extra_config["l2_residency"]["publishers"]`` is set.
    """

    def __init__(
        self,
        residency: L2Residency,
        settings: Mapping[str, Any],
        encoder: KVEventEncoder | None,
    ) -> None:
        """Build the publisher.

        Args:
            residency: The view whose changes to publish.
            settings: ``extra_config["l2_residency"]``.
            encoder: Turns a batch of block events into the wire payload;
                required when ``publishers`` is set.

        Raises:
            ValueError: If publishers are configured without an
                ``encoder``, ``block_size`` is missing or not a positive
                integer divisor of the chunk size, ``heartbeat_seconds`` is not
                a finite positive number, ``medium`` is not a non-blank string, the
                retired ``mediums`` key is set, or a publisher's scope is not
                ``pool:<backend>`` or lacks a non-empty
                ``model``, ``pub`` or ``snapshot``, has an empty
                ``topic_model``, selects LoRA keys, or selects a target
                (``model`` and ``tags``) the view does not export.
        """
        self._residency = residency
        self._stop = threading.Event()
        self._publishers: dict[str, Mapping[str, Any]] = dict(
            settings.get("publishers", {})
        )
        if not self._publishers:
            return
        if encoder is None:
            raise ValueError(
                "l2_residency publishers need MPCoordinatorConfig."
                "l2_residency_encoder (lmcache coordinator --l2-residency-wire)"
            )
        self._encode = encoder
        if "block_size" not in settings:
            raise ValueError("block_size is required: the consumer's block size")
        self._block_size = settings["block_size"]
        if (
            type(self._block_size) is not int
            or self._block_size <= 0
            or residency.chunk_size % self._block_size
        ):
            raise ValueError(
                f"block_size {self._block_size} must be a positive divisor of "
                f"the chunk size {residency.chunk_size}"
            )
        self._heartbeat = settings.get("heartbeat_seconds", 1.0)
        if (
            type(self._heartbeat) not in (int, float)
            or not math.isfinite(self._heartbeat)
            or self._heartbeat <= 0
        ):
            raise ValueError(f"heartbeat_seconds must be > 0 (got {self._heartbeat})")
        if "mediums" in settings:
            # Silently falling back to the default would hide a medium a
            # consumer filters on.
            raise ValueError("mediums is replaced by medium (one name for pools)")
        self._medium = settings.get("medium", _DEFAULT_MEDIUM)
        if not isinstance(self._medium, str) or not self._medium.strip():
            raise ValueError(f"medium must be a non-blank name (got {self._medium!r})")
        # scope -> the one export target its stream carries.
        self._targets: dict[str, ExportTarget] = {}
        for scope, spec in self._publishers.items():
            kind, _, backend = str(scope).partition(":")
            # Scope names must match the view's exactly: "pool:fs " is not "pool:fs".
            if (
                not isinstance(scope, str)
                or kind != "pool"
                or not backend
                or backend != backend.strip()
            ):
                raise ValueError(f"publisher scope {scope!r} must be pool:<backend>")
            if not isinstance(spec, Mapping):
                raise ValueError(f"publisher {scope!r} must be a mapping")
            missing = [
                f
                for f in _STREAM_FIELDS
                if not isinstance(spec.get(f), str) or not spec[f]
            ]
            topic_model = spec.get("topic_model", spec.get("model"))
            if missing or not isinstance(topic_model, str) or not topic_model:
                raise ValueError(
                    f"publisher {scope!r} needs non-empty {missing or 'topic_model'}"
                )
            target = self._targets[scope] = export_target(
                {"model": spec["model"], "tags": spec.get("tags", {})}
            )
            if any(tag == "lora" for tag, _ in target[1]):
                # Blocks go out with lora_id None, so a router would credit
                # adapter KV to base-model requests.
                raise ValueError(
                    f"publisher {scope!r} selects LoRA keys, which this stream "
                    f"cannot label with their adapter"
                )
            if target not in residency.targets:
                raise ValueError(
                    f"publisher {scope!r} selects {target}, which l2_residency."
                    f"models does not list (tags must match exactly)"
                )

    @classmethod
    def from_config(
        cls, config: "MPCoordinatorConfig", views: "Registry[View]"
    ) -> "L2ResidencyPublisher":
        """Build from ``extra_config["l2_residency"]``.

        Args:
            config: The coordinator configuration.
            views: The registry holding the residency view.

        Raises:
            ValueError: If publishers are configured but the residency view is
                not enabled, or the settings are invalid (see :meth:`__init__`).
        """
        residency = views.get(L2Residency)
        section = config.extra_config.get(_CONFIG_KEY)
        # Read the section as the view does: anything but a mapping is off.
        settings: Mapping[str, Any] = (
            cast("Mapping[str, Any]", section) if isinstance(section, Mapping) else {}
        )
        if settings.get("publishers") and not residency.enabled:
            raise ValueError(
                "L2ResidencyPublisher needs extra_config['l2_residency']['models']"
            )
        return cls(residency, settings, config.l2_residency_encoder)

    @asynccontextmanager
    async def run(self, runtime: ControllerRuntime) -> AsyncIterator[None]:
        """Load restored residency, bind every stream, then publish until
        shutdown.

        Args:
            runtime: Unused; publishing runs on its own thread.

        Raises:
            zmq.ZMQError: If a socket cannot bind; nothing stays bound.
        """
        if not self._publishers:
            yield
            return
        self._residency.rebuild()
        ctx = zmq.Context()
        streams = []
        try:
            for scope, spec in self._publishers.items():
                pub = ctx.socket(zmq.PUB)
                pub.bind(spec["pub"])
                # ROUTER, not REP: a reply that fails to send must not leave
                # the socket waiting to send, which would refuse every reader.
                rep = ctx.socket(zmq.ROUTER)
                rep.bind(spec["snapshot"])
                streams.append(
                    _Stream(
                        scope=scope,
                        target=self._targets[scope],
                        topic=(
                            f"kv@{scope}@{spec.get('topic_model', spec['model'])}"
                        ).encode(),
                        medium=self._medium,
                        pub=pub,
                        snapshot=rep,
                        blocks=_Blocks(self._block_size, self._medium),
                    )
                )
        except zmq.ZMQError:
            ctx.destroy(linger=0)
            raise
        thread = threading.Thread(
            target=self._serve,
            args=(ctx, streams),
            name="l2-residency-publisher",
            daemon=True,
        )
        thread.start()
        try:
            yield
        finally:
            self._stop.set()
            thread.join(timeout=5)

    # -- Internals -------------------------------------------------------------

    def _serve(self, ctx: zmq.Context, streams: list[_Stream]) -> None:
        poller = zmq.Poller()
        for stream in streams:
            poller.register(stream.snapshot, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                ready = dict(poller.poll(int(_POLL_SECONDS * 1000)))
                for stream in streams:
                    # Background-loop body: one stream's failure must not
                    # stop the others, and the failed one starts over, since
                    # its block references may no longer match its readers.
                    try:
                        # Publish first, so a stream has started (and has its
                        # publisher id) before it answers a snapshot.
                        self._publish(stream)
                        if stream.snapshot in ready:
                            self._answer_snapshot(stream)
                    except Exception:
                        logger.exception(
                            "L2 residency stream %s failed; restarting it",
                            stream.scope,
                        )
                        stream.sent_seq = None
        finally:
            ctx.destroy(linger=0)

    def _answer_snapshot(self, stream: _Stream) -> None:
        frames = stream.snapshot.recv_multipart()
        if b"" not in frames:
            return  # not from a REQ socket: there is no envelope to answer
        # A REQ envelope is every frame up to the empty delimiter: identity,
        # and a request id too when the reader sets REQ_CORRELATE.
        split = frames.index(b"") + 1
        envelope, body = frames[:split], frames[split:]
        if body != [b"snapshot"]:
            stream.snapshot.send_multipart([*envelope, b""])
            return
        try:
            frames = self._snapshot_frames(stream)
        except Exception:
            # An empty reply is a failed snapshot, which the reader retries.
            stream.snapshot.send_multipart([*envelope, b""])
            raise
        stream.snapshot.send_multipart([*envelope, *frames])

    def _publish(self, stream: _Stream) -> None:
        if stream.sent_seq is None:
            self._start(stream)
            return
        records, _, lost = self._residency.read(stream.scope, stream.sent_seq)
        if lost:
            logger.warning(
                "L2 residency stream %s fell behind the change log; restarting it",
                stream.scope,
            )
            self._start(stream)
            return
        for record in records:
            # Another target's change, or one whose blocks are already
            # announced, still takes its sequence number, sent empty, so
            # the stream has no gap that would force a reload.
            event = (
                stream.blocks.apply(record)
                if (record.model_name, record.tags) == stream.target
                else None
            )
            self._send(stream, record.seq, [] if event is None else [event])
        if (
            stream.last_frames is not None
            and time.monotonic() - stream.last_send >= self._heartbeat
        ):
            # Re-send the last batch as is: readers that got it skip it as a
            # duplicate, a reader that lost it applies it, and a fresh
            # reader learns the sequence and asks for a snapshot.
            stream.last_send = time.monotonic()
            stream.pub.send_multipart(stream.last_frames)

    def _start(self, stream: _Stream) -> None:
        """Start ``stream`` at the view's snapshot under a new publisher id.

        Readers apply no batch at or before the snapshot's cut, and a new
        id makes each of them reload, so the stream's block references
        match theirs whatever happened before.
        """
        cut, records = self._residency.snapshot(stream.scope)
        stream.blocks = _Blocks(self._block_size, stream.medium)
        for record in records:
            if (record.model_name, record.tags) == stream.target:
                stream.blocks.apply(record)
        stream.publisher_id = os.urandom(16)
        self._send(stream, cut, [])

    def _send(self, stream: _Stream, seq: int, events: list[CacheEvent]) -> None:
        """Send one batch and keep it for the heartbeat."""
        frames = (
            stream.topic,
            seq.to_bytes(8, "big"),
            self._encode(events, False, stream.publisher_id),
        )
        stream.sent_seq = seq
        stream.last_frames = frames
        stream.last_send = time.monotonic()
        stream.pub.send_multipart(frames)

    def _snapshot_frames(self, stream: _Stream) -> list[bytes]:
        cut, records = self._residency.snapshot(stream.scope)
        blocks = _Blocks(self._block_size, stream.medium)
        events: list[CacheEvent] = []
        for record in records:
            if (record.model_name, record.tags) == stream.target:
                event = blocks.apply(record)
                if event is not None:
                    events.append(event)
        # The first payload clears the reader's blocks, even with no events.
        # The first payload's clear takes one of its event slots.
        first = _SNAPSHOT_EVENTS_PER_BATCH - 1
        batches = [self._encode(events[:first], True, stream.publisher_id)]
        batches += [
            self._encode(
                events[i : i + _SNAPSHOT_EVENTS_PER_BATCH], False, stream.publisher_id
            )
            for i in range(first, len(events), _SNAPSHOT_EVENTS_PER_BATCH)
        ]
        return [cut.to_bytes(8, "big", signed=True), stream.publisher_id, *batches]
