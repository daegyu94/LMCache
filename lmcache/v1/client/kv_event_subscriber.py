# SPDX-License-Identifier: Apache-2.0
"""Engine-neutral reception of the MP CPU KV-event stream."""

# Standard
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
import threading

# First Party
from lmcache.v1.common.custom_types import (
    KV_EVENT_KIND_REMOVED,
    EventBinding,
    KVEventBatch,
    KVEventProfile,
    KVEventRecord,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import TOKEN_STRIDE, unpack_token_ids
from lmcache.v1.common.utils import CacheEvent, CacheRemoveEvent, CacheStoreEvent
from lmcache.v1.transport.futures import MessagingStream
from lmcache.v1.transport.request_client import RequestClient

logger = init_logger(__name__)

_BATCH_SIZE = 1024
_RECONNECT_DELAY = 1.0


@dataclass(frozen=True)
class KVEventStreamClosed:
    """Invalidate the consumer's CPU placements after a stream failure.

    ``error=None`` signals a transient disconnect followed by replay from zero.
    A non-None error is terminal; the consumer owns the failure policy.
    """

    error: str | None = None


class KVEventLedger:
    """Turn one server's chunk records into engine-block placements.

    Chunks that share a prefix and differ later inside one LMCache chunk also
    share their leading engine blocks. Routers index single blocks, so a block
    is announced with its first chunk and withdrawn with its last. Each
    medium (L1 ``CPU``, MP-local L2 ``STORAGE``) is counted on its own, since
    a router keeps one placement per block and medium. The caller serializes
    all calls.
    """

    def __init__(self) -> None:
        self._chunks: set[tuple[str, EventBinding]] = set()
        # Number of announced chunks that contain each (medium, block).
        self._blocks: dict[tuple[str, bytes | int], int] = {}

    def apply(self, record: KVEventRecord) -> list[CacheEvent]:
        """Apply one chunk record.

        Args:
            record: Stored or removed record of the subscribed profile.

        Returns:
            One store event per run of newly placed blocks, each with its own
            tokens and parent, or one removal of the blocks no other chunk
            holds. Empty for a replayed store, an unknown removal, or a change
            that other chunks fully cover.
        """
        binding = record.binding
        hashes = binding.block_hashes
        medium = record.medium
        chunk = (medium, binding)
        if record.kind == KV_EVENT_KIND_REMOVED:
            if chunk not in self._chunks:
                return []
            self._chunks.remove(chunk)
            gone: list[int | bytes] = []
            for block in hashes:
                self._blocks[medium, block] -= 1
                if not self._blocks[medium, block]:
                    del self._blocks[medium, block]
                    gone.append(block)
            return [CacheRemoveEvent(gone, medium)] if gone else []
        if chunk in self._chunks:
            return []
        self._chunks.add(chunk)
        new = [
            i for i, block in enumerate(hashes) if (medium, block) not in self._blocks
        ]
        for block in hashes:
            self._blocks[medium, block] = self._blocks.get((medium, block), 0) + 1
        size = binding.profile.block_size
        events: list[CacheEvent] = []
        # Consecutive indexes keep a constant distance to their position.
        for _, run in groupby(enumerate(new), lambda item: item[1] - item[0]):
            indexes = [index for _, index in run]
            first, end = indexes[0], indexes[-1] + 1
            stride = size * TOKEN_STRIDE
            events.append(
                CacheStoreEvent(
                    block_hashes=list(hashes[first:end]),
                    parent_block_hash=(
                        hashes[first - 1] if first else binding.parent_block_hash
                    ),
                    token_ids=unpack_token_ids(
                        record.token_bytes[first * stride : end * stride]
                    ),
                    block_size=size,
                    lora_id=None,
                    medium=record.medium,
                    lora_name=None,
                )
            )
        return events

    def reset(self) -> list[CacheEvent]:
        """Forget every chunk after a restart, event loss or disconnect.

        Returns:
            One removal of all announced blocks per medium, or an empty list.
        """
        by_medium: dict[str, list[bytes | int]] = {}
        for medium, block in self._blocks:
            by_medium.setdefault(medium, []).append(block)
        events: list[CacheEvent] = [
            CacheRemoveEvent(blocks, medium) for medium, blocks in by_medium.items()
        ]
        self._chunks.clear()
        self._blocks.clear()
        return events


class MPKVEventSubscriber:
    """Borrow a request client and own one event stream and receiver thread.

    The owning adapter controls heartbeat, client lifetime, and event
    conversion. Batches and stream failures retain their arrival order. The
    consumer must drain updates on notification; no second consumer may drain
    concurrently. Disabled batches and terminal failures stop reception.

    Args:
        req_client: Borrowed client, kept alive until after ``close`` returns.
        instance_id: Owner's identity used for subscription liveness.
        model_name: Model namespace used to filter the server's event log.
        world_size: KV world size the engine's workers register with.
        profile: Native identity contract the engine's workers register. A
            server whose registration differs rejects the subscription, which
            is a terminal failure.
        on_update: Receiver-thread callback invoked outside the subscriber lock.
            It must drain updates before returning and must not call ``close``.
            Stream-closure updates must be handled without raising.
            This preserves asynchronous adapter metrics and failure handling.
    """

    def __init__(
        self,
        req_client: RequestClient,
        instance_id: int,
        model_name: str,
        world_size: int,
        profile: KVEventProfile,
        on_update: Callable[["MPKVEventSubscriber"], None],
    ) -> None:
        self._client = req_client
        self._instance_id = instance_id
        self._model_name = model_name
        self._world_size = world_size
        self._profile = profile
        self._on_update = on_update
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stream: MessagingStream[KVEventBatch] | None = None
        self._pending: list[KVEventBatch | KVEventStreamClosed] = []
        self._thread = threading.Thread(
            target=self._receive, name="lmcache-kv-events", daemon=True
        )

    def start(self) -> None:
        """Start reception once; repeated calls do not restart a stopped stream.

        Raises:
            RuntimeError: If the subscriber has been closed.
        """
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("KV event subscriber is closed")
            if self._thread.ident is None:
                self._thread.start()

    def drain(self) -> list[KVEventBatch | KVEventStreamClosed]:
        """Remove and return pending batches and stream failures in source order.

        Call from ``on_update``. The consumer interprets batch incarnation/loss
        fields and applies its event-conversion and failure policies.

        Returns:
            Updates received since the previous drain, or an empty list.
        """
        with self._lock:
            pending, self._pending = self._pending, []
            return pending

    def close(self) -> None:
        """Cancel and join reception without closing the borrowed request client.

        Idempotent, including before ``start``. Call from the owning engine
        thread without holding locks needed by ``on_update``. An in-flight
        subscription call must return before its stream can be cancelled.
        """
        with self._lock:
            self._stop.set()
            stream = self._stream
            started = self._thread.ident is not None
        if stream is not None:
            stream.close()
        if started:
            self._thread.join()

    def _publish(self, update: KVEventBatch | KVEventStreamClosed) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            self._pending.append(update)
        self._on_update(self)

    def _receive(self) -> None:
        while not self._stop.is_set():
            stream = None
            try:
                stream = self._client.subscribe_kv_events(
                    self._instance_id,
                    self._model_name,
                    0,
                    _BATCH_SIZE,
                    self._world_size,
                    self._profile,
                )
                with self._lock:
                    if self._stop.is_set():
                        return
                    self._stream = stream
                for batch in stream:
                    if self._stop.is_set():
                        return
                    self._publish(batch)
                    if not batch.enabled:
                        return
                raise ConnectionError("KV event subscription ended")
            except ConnectionError as exc:
                if not self._stop.is_set():
                    logger.warning("Reconnecting KV event subscription: %s", exc)
                    self._publish(KVEventStreamClosed())
            except Exception as exc:
                if not self._stop.is_set():
                    logger.exception("KV event subscription failed")
                    self._publish(KVEventStreamClosed(error=str(exc)))
                return
            finally:
                if stream is not None:
                    stream.close()
                with self._lock:
                    self._stream = None
            if self._stop.wait(_RECONNECT_DELAY):
                return
