# SPDX-License-Identifier: Apache-2.0
"""CPU KV-event subscriptions and replay for the MP server."""

# Standard
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import islice
import threading
import time

# First Party
from lmcache.v1.common.custom_types import (
    KV_EVENT_KIND_REMOVED,
    KV_EVENT_KIND_STORED,
    KV_EVENT_MEDIUM_CPU,
    KV_EVENT_MEDIUM_STORAGE,
    EventBinding,
    IPCCacheServerKey,
    KVEventBatch,
    KVEventProfile,
    KVEventRecord,
)
from lmcache.v1.common.token_codec import TOKEN_STRIDE
from lmcache.v1.distributed.api import ObjectKey, get_kv_worker_ids
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    InstanceLivenessTarget,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.request_handler import request_handler
from lmcache.v1.transport.errors import InvalidRequestError
from lmcache.v1.transport.futures import MessagingStream

_LOOKUP_CANDIDATE_CACHE_SIZE = 65536
_ChunkKey = tuple[str, int, str, tuple[tuple[str, str], ...], bytes]


def _chunk_key(key: ObjectKey) -> _ChunkKey:
    """Scope content by model, world, salt and identity tags, across rank/group."""
    return (
        key.model_name,
        ObjectKey.WorldSizeFromKVRank(key.kv_rank),
        key.cache_salt,
        tuple(key.identity.tags.items()),
        key.chunk_hash,
    )


def _no_event_profile(model_name: str, world_size: int) -> KVEventProfile | None:
    """Profile lookup for a server without the LMCache-driven transfer path."""
    return None


def _check_chain(
    op: str,
    key: IPCCacheServerKey,
    profile: KVEventProfile,
    first_chunk: int,
    chunk_size: int,
) -> list[tuple[EventBinding, bytes]]:
    """Check a request's bindings as one chain and slice each chunk's tokens.

    Args:
        op: Request name for error messages ("STORE" or "LOOKUP").
        key: Key with at least one binding and packed tokens from 0.
        profile: Profile every binding must carry.
        first_chunk: Index of the chunk the first binding describes.
        chunk_size: Number of tokens per complete storage chunk.

    Returns:
        One (binding, packed chunk tokens) pair per binding, in order.

    Raises:
        InvalidRequestError: The first parent does not match first_chunk, or a
            binding's profile, block count or parent breaks the chain.
    """
    parent = key.event_bindings[0].parent_block_hash
    if (first_chunk == 0) != (parent is None):
        raise InvalidRequestError(f"native {op} binding has an invalid first parent")
    checked = []
    for i, binding in enumerate(key.event_bindings):
        if (
            binding.profile != profile
            or binding.parent_block_hash != parent
            or len(binding.block_hashes) * profile.block_size != chunk_size
        ):
            raise InvalidRequestError(
                f"native {op} binding profile, block geometry or parent mismatch"
            )
        stride = chunk_size * TOKEN_STRIDE
        start = (first_chunk + i) * stride
        checked.append((binding, key.token_bytes[start : start + stride]))
        parent = binding.block_hashes[-1]
    return checked


@dataclass
class _BoundChunk:
    binding: EventBinding
    token_bytes: bytes
    pending: set[str] = field(default_factory=set)


class CommittedKVResidency:
    """Project committed L1 copies onto complete chunks.

    The owning KVEventModule serializes every call under its event lock.
    Owners are retained only while their ObjectKey has a readable copy.

    Args:
        layouts: Registered geometry supplying object groups and their TP/DCP
            shard replication; ObjectKey supplies the KV world size.
    """

    def __init__(self, layouts: LayoutDescRegistry) -> None:
        self._layouts = layouts
        self._owners: dict[_ChunkKey, dict[ObjectKey, set[str]]] = {}

    def commit(self, key: ObjectKey, l1_tag: str) -> None:
        """Record a completed readable copy; duplicate notifications are idempotent.

        Args:
            key: The committed object, including rank, group, salt and identity tags.
            l1_tag: The L1 manager that completed the write.
        """
        objects = self._owners.setdefault(_chunk_key(key), {})
        objects.setdefault(key, set()).add(l1_tag)

    def evict(self, key: ObjectKey, l1_tag: str) -> None:
        """Forget one L1 copy, removing owner state when its final copy is gone.

        Args:
            key: The object removed from L1.
            l1_tag: The L1 manager that removed it. Unknown copies are ignored.
        """
        chunk = _chunk_key(key)
        objects = self._owners.get(chunk)
        if objects is None:
            return
        owners = objects.get(key)
        if owners is not None:
            owners.discard(l1_tag)
            if not owners:
                del objects[key]
                if not objects:
                    del self._owners[chunk]

    def has_objects(self, chunk: _ChunkKey) -> bool:
        """Return whether any rank/group of this chunk still has an L1 owner."""
        return chunk in self._owners

    def is_committed(self, chunk: _ChunkKey) -> bool:
        """Return whether every distinct registered group shard has an L1 copy.

        Args:
            chunk: The chunk's model, world size, salt, tags and hash.

        Returns:
            False for missing or empty registered geometry, or an
            incomplete chunk. TP replicas require one object per DCP shard.
            Different L1 tags may supply different required objects.
        """
        model_name, world_size = chunk[:2]
        geometry = self._layouts.find_group_shard_geometry(model_name, world_size)
        if not world_size or geometry is None:
            return False
        objects = self._owners.get(chunk)
        if not objects:
            return False
        identity = next(iter(objects)).identity
        groups, replication = geometry
        return all(
            ObjectKey(
                identity=identity,
                kv_rank=ObjectKey.ComputeKVRank(world_size, rank, world_size, rank),
                object_group_id=group,
            )
            in objects
            for group in groups
            for rank in get_kv_worker_ids(
                world_size,
                replication.tp_replicas(group),
                replication.dcp_shards(group),
            )
        )

    def clear(self) -> None:
        """Discard all ownership after event loss makes the projection unreliable."""
        self._owners.clear()


class KVEventModule(DiscoverableModule, InstanceLivenessTarget):
    """Own CPU event records, native bindings, and event subscriptions.

    Args:
        ctx: Shared engine context providing the event bus.
        kv_event_log_size: Records retained for replay; zero disables the channel.

    Raises:
        ValueError: If kv_event_log_size is negative.

    The existing management reaper refreshes and expires subscriptions through
    InstanceLivenessTarget. Subscription expiry does not reap transfer state.
    """

    module_name = "kv_events"
    # Build after both transfer classes so reverse close order stops event
    # subscriptions before any enabled transfer module releases its state.
    module_dependencies = (
        LMCacheDrivenTransferModule,
        EngineDrivenTransferModule,
        LookupModule,
    )

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the event channel; a disabled channel still serves subscribers."""
        module = cls(
            build_ctx.engine_context,
            kv_event_log_size=build_ctx.mp_config.kv_event_log_size,
        )
        if not module.enabled:
            return module
        transfer = next(
            (
                dependency
                for dependency in build_ctx.built
                if isinstance(dependency, LMCacheDrivenTransferModule)
            ),
            None,
        )
        # Profiles are registered on the LMCache-driven path only.
        if transfer is not None:
            transfer.bind_store_events = module.bind_store
            module.find_event_profile = transfer.find_event_profile
        for dependency in build_ctx.built:
            if isinstance(dependency, LookupModule):
                dependency.check_lookup_bindings = module.check_lookup_bindings
                dependency.offer_lookup_bindings = module.offer_lookup_bindings
        return module

    def __init__(
        self,
        ctx: MPCacheServerContext,
        kv_event_log_size: int = MPServerConfig.kv_event_log_size,
    ) -> None:
        if kv_event_log_size < 0:
            raise ValueError(
                f"kv_event_log_size must be >= 0 (got {kv_event_log_size})"
            )
        self._ctx = ctx
        self._kv_events_enabled = kv_event_log_size > 0 and bool(
            self._ctx.event_bus.enabled
        )
        self._kv_event_log: deque[KVEventRecord] = deque(maxlen=kv_event_log_size)
        self._kv_event_lock = threading.Condition()
        self._kv_event_streams: dict[
            int, tuple[MessagingStream[KVEventBatch], float]
        ] = {}
        self._kv_event_incarnation = time.time_ns()
        self._kv_event_next_seq = 1
        self._kv_event_dropped = self._kv_event_lost_markers = 0
        self._discard_until_empty = False
        self._kv_event_unbound_stores = 0
        self._residency = CommittedKVResidency(ctx.layout_desc_registry)
        # MP-local L2 copies, owned per adapter type. Shared pools are
        # readable by every server and are not this engine's to announce.
        self._l2_residency = CommittedKVResidency(ctx.layout_desc_registry)
        # Latest Stored record of each announced chunk, per medium: a Removed
        # repeats the identities that were published, whatever the chunk is
        # bound to by then.
        self._announced: dict[_ChunkKey, KVEventRecord] = {}
        self._announced_l2: dict[_ChunkKey, KVEventRecord] = {}
        self._bound: dict[_ChunkKey, _BoundChunk] = {}
        self._pending_stores: dict[str, tuple[_ChunkKey, ...]] = {}
        # Scope's registered event profile, set by create from the
        # LMCache-driven transfer module; without it no scope has a profile.
        self.find_event_profile: Callable[[str, int], KVEventProfile | None] = (
            _no_event_profile
        )
        # LOOKUP descriptors, promoted to _bound when their chunk commits to L1
        # or, for an L1 hit, as soon as they arrive.
        self._lookup_candidates: OrderedDict[_ChunkKey, tuple[EventBinding, bytes]] = (
            OrderedDict()
        )
        if not self._kv_events_enabled:
            return
        self._ctx.event_bus.subscribe_drops(self._record_kv_event_loss)
        for event_type in (
            EventType.MP_STORE_BINDINGS_RELEASED,
            EventType.MP_LOOKUP_BINDINGS,
            EventType.L1_WRITE_FINISHED,
            EventType.L1_WRITE_FINISHED_AND_READ_RESERVED,
            EventType.L1_KEYS_EVICTED,
            EventType.L2_KEYS_STORED,
            EventType.L2_KEYS_DELETED,
        ):
            self._ctx.event_bus.subscribe(event_type, self._record_kv_event)
        register_gauge(
            "lmcache.kv_events",
            "lmcache_mp.kv_events.log_depth",
            "Cache-event records retained for subscribers and reconnects.",
            lambda: len(self._kv_event_log),
        )

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context."""
        return self._ctx

    @property
    def enabled(self) -> bool:
        """Whether the server records events and can advertise the channel."""
        return self._kv_events_enabled

    def report_status(self) -> dict:
        """Return a consistent snapshot under the existing kv_events status key."""
        with self._kv_event_lock:
            return {
                "kv_events": {
                    "enabled": self._kv_events_enabled,
                    "incarnation": self._kv_event_incarnation,
                    "log_depth": len(self._kv_event_log),
                    "log_capacity": self._kv_event_log.maxlen,
                    "next_seq": self._kv_event_next_seq,
                    "lost_markers": self._kv_event_lost_markers,
                    "unbound_stores": self._kv_event_unbound_stores,
                    "subscribers": len(self._kv_event_streams),
                }
            }

    def close(self) -> None:
        """Close all subscriptions and wake their readers."""
        with self._kv_event_lock:
            self._pending_stores.clear()
            self._bound.clear()
            for stream, _ in list(self._kv_event_streams.values()):
                stream.close()

    def touch_instance(self, instance_id: int) -> None:
        """Refresh an existing subscription's last-seen time on its owner's PING."""
        with self._kv_event_lock:
            if instance_id in self._kv_event_streams:
                stream, _ = self._kv_event_streams[instance_id]
                self._kv_event_streams[instance_id] = (stream, time.monotonic())

    def reap_stale_instances(
        self, reap_timeout_s: float, registration_grace_s: float
    ) -> list[int]:
        """Close subscriptions silent for reap_timeout_s seconds; zero disables it.

        Return no worker IDs: subscription expiry must not reap cache registrations.
        Transfer modules own registration_grace_s and worker-registration expiry.
        """
        if reap_timeout_s > 0:
            with self._kv_event_lock:
                now = time.monotonic()
                for stream, seen in list(self._kv_event_streams.values()):
                    if now - seen > reap_timeout_s:
                        stream.close()
        return []

    def drop_instance_state(self, instance_id: int) -> None:
        """Close the subscription when a transfer module reaps instance_id."""
        with self._kv_event_lock:
            current = self._kv_event_streams.get(instance_id)
            if current is not None:
                current[0].close()

    @request_handler()
    def subscribe_kv_events(
        self,
        instance_id: int,
        model_name: str,
        cursor: int,
        max_events: int,
        world_size: int,
        profile: KVEventProfile,
    ) -> MessagingStream[KVEventBatch]:
        """Subscribe to one profile's CPU changes, replaying records after cursor.

        Sends an initial status batch, then waits for matching events or loss.
        Each instance identity owns at most one subscription. Closing it or
        expiring its liveness wakes its reader. Slow subscribers share the
        bounded replay log.

        Args:
            instance_id: Subscription identity, refreshed by PING.
            model_name: Registered model name.
            cursor: Last sequence number already seen; 0 replays the whole log.
            max_events: Records per batch, in [1, 1024].
            world_size: Registered KV world size.
            profile: Native identity contract of the subscribing engine.

        Returns:
            A stream of batches holding only this scope's and profile's records.

        Raises:
            InvalidRequestError: The cursor, world size or page size is invalid, or the
                scope's live registrations use another profile. A scope without
                a registered profile is accepted: after a server restart the
                scheduler can reconnect before its workers register again.
        """
        if cursor < 0 or world_size <= 0 or not 0 < max_events <= 1024:
            raise InvalidRequestError(
                "cursor must be >= 0, world_size positive and max_events in [1, 1024]"
            )
        registered = self.find_event_profile(model_name, world_size)
        if registered is not None and registered != profile:
            raise InvalidRequestError(
                f"KV event profile does not match the registration of model "
                f"{model_name!r}, world size {world_size}"
            )
        first = True

        def read(closed: threading.Event) -> KVEventBatch:
            nonlocal cursor, first
            with self._kv_event_lock:
                while not closed.is_set():
                    batch = self.read_kv_events(
                        model_name, cursor, max_events, world_size, profile
                    )
                    cursor = batch.next_cursor
                    if not first and not batch.enabled:
                        raise StopIteration
                    if first or batch.events or batch.lost or not batch.enabled:
                        first = False
                        return batch
                    self._kv_event_lock.wait()
            raise StopIteration

        def cancel() -> None:
            with self._kv_event_lock:
                current = self._kv_event_streams.get(instance_id)
                if current is not None and current[0] is stream:
                    del self._kv_event_streams[instance_id]
                self._kv_event_lock.notify_all()

        stream = MessagingStream(read, cancel)
        with self._kv_event_lock:
            previous = self._kv_event_streams.get(instance_id)
            if previous is not None:
                previous[0].close()
            self._kv_event_streams[instance_id] = (stream, time.monotonic())
        return stream

    def read_kv_events(
        self,
        model_name: str,
        cursor: int,
        max_events: int,
        world_size: int,
        profile: KVEventProfile,
    ) -> KVEventBatch:
        """Read up to max_events records of one scope and profile after cursor.

        Returns a restart/loss marker and the next cursor in KVEventBatch.
        Raises ValueError for a negative cursor or nonpositive page size.
        Disabled channels return enabled=False and no events.
        """
        if cursor < 0 or max_events <= 0:
            raise ValueError("cursor must be >= 0 and max_events must be positive")
        with self._kv_event_lock:
            records: list[KVEventRecord] = []
            next_cursor, lost = 0, False
            if self._kv_events_enabled:
                last = self._kv_event_next_seq - 1
                first = self._kv_event_log[0].seq if self._kv_event_log else last + 1
                lost = cursor + 1 < first or cursor > last
                next_cursor = max(first - 1, min(cursor, last))
                for record in islice(
                    self._kv_event_log, max(0, cursor + 1 - first), None
                ):
                    next_cursor = record.seq
                    if (
                        record.model_name == model_name
                        and record.world_size == world_size
                        and record.binding.profile == profile
                    ):
                        records.append(record)
                        if len(records) == max_events:
                            break
            return KVEventBatch(
                enabled=self._kv_events_enabled,
                incarnation=self._kv_event_incarnation,
                next_cursor=next_cursor,
                lost=lost,
                events=records,
            )

    def bind_store(
        self,
        key: IPCCacheServerKey,
        objects: Sequence[ObjectKey],
        profile: KVEventProfile | None,
        chunk_size: int,
        transfer: str,
    ) -> None:
        """Reserve a descriptor per complete chunk until host completion.

        Args:
            key: STORE range, packed tokens and engine-native block identities.
            objects: Keys for the first object group, in STORE order.
            profile: Profile accepted for the worker's registered context.
            chunk_size: Number of tokens per complete storage chunk.
            transfer: Process-unique STORE key from next_transfer_key().

        Raises:
            InvalidRequestError: The profile, range, chain or descriptors disagree.
                No binding is changed if any chunk is rejected.
        """
        if key.cache_salt:
            raise InvalidRequestError("native STORE bindings require an unsalted key")
        if (
            not key.event_bindings
            or profile is None
            or key.start % chunk_size
            # A chunk-hash key carries no tokens to announce.
            or key.end * TOKEN_STRIDE > len(key.token_bytes)
            or not 0 <= key.start < key.end
            or len(objects) != len(key.event_bindings)
            or len(objects) != (key.end - key.start) // chunk_size
        ):
            raise InvalidRequestError(
                "native STORE binding profile or chunk range mismatch"
            )
        prepared: dict[_ChunkKey, tuple[EventBinding, bytes]] = {}
        checked = _check_chain(
            "STORE", key, profile, key.start // chunk_size, chunk_size
        )
        for obj, (binding, packed) in zip(objects, checked, strict=True):
            chunk = _chunk_key(obj)
            if chunk in prepared and prepared[chunk] != (binding, packed):
                raise InvalidRequestError(
                    "conflicting native STORE binding within request"
                )
            prepared[chunk] = binding, packed
        with self._kv_event_lock:
            if (
                self._discard_until_empty
                or self._ctx.event_bus.dropped_events_count() > self._kv_event_dropped
            ):
                raise InvalidRequestError(
                    "native STORE binding unavailable during event loss recovery"
                )
            for chunk, (binding, packed) in prepared.items():
                old = self._bound.get(chunk)
                if old is not None and (
                    old.binding != binding or old.token_bytes != packed
                ):
                    raise InvalidRequestError("conflicting native STORE binding")
            for chunk, (binding, packed) in prepared.items():
                self._bound.setdefault(chunk, _BoundChunk(binding, packed)).pending.add(
                    transfer
                )
            self._pending_stores[transfer] = tuple(prepared)
            # The chunk may already be in L1, stored or loaded without a binding.
            for chunk in prepared:
                self._sync_announcement(chunk)

    def check_lookup_bindings(
        self,
        key: IPCCacheServerKey,
        first_chunk: int,
        num_chunks: int,
        chunk_size: int,
    ) -> None:
        """Validate a LOOKUP's bindings before the lookup changes any state.

        Args:
            key: LOOKUP key with packed tokens from 0 and one binding per
                looked-up complete chunk.
            first_chunk: Index of the first looked-up chunk.
            num_chunks: Number of looked-up complete chunks.
            chunk_size: Number of tokens per complete storage chunk.

        Raises:
            InvalidRequestError: The key is salted, the scope has no profile,
                or the count, range, profile, geometry or parent chain disagree.
        """
        if key.cache_salt:
            raise InvalidRequestError("native LOOKUP bindings require an unsalted key")
        profile = self.find_event_profile(key.model_name, key.world_size)
        if (
            profile is None
            or num_chunks <= 0
            or len(key.event_bindings) != num_chunks
            or (first_chunk + num_chunks) * chunk_size * TOKEN_STRIDE
            > len(key.token_bytes)
        ):
            raise InvalidRequestError(
                "native LOOKUP binding profile or chunk range mismatch"
            )
        _check_chain("LOOKUP", key, profile, first_chunk, chunk_size)

    def offer_lookup_bindings(
        self,
        key: IPCCacheServerKey,
        sample: ObjectKey,
        chunk_hashes: Sequence[bytes],
        first_chunk: int,
        chunk_size: int,
    ) -> None:
        """Queue a checked LOOKUP's descriptors for chunks its prefetch may load.

        A prefetch can commit chunks to L1 that this server's engine never
        stored (loaded from L2 or a P2P peer). A descriptor is retained once
        its chunk is in L1 without one, and then lives like a STORE's.
        Descriptors of chunks that never commit age out of a bounded cache.
        They travel on the event bus so that L1 notifications queued before
        the lookup cannot consume them.

        Args:
            key: LOOKUP key accepted by check_lookup_bindings.
            sample: Any object key of the lookup; supplies the chunk scope.
            chunk_hashes: Hashes of the looked-up complete chunks, in order,
                one per binding.
            first_chunk: Index of the first looked-up chunk.
            chunk_size: Number of tokens per complete storage chunk.
        """
        scope = _chunk_key(sample)[:-1]
        stride = chunk_size * TOKEN_STRIDE
        candidates = []
        for i, (chunk_hash, binding) in enumerate(
            zip(chunk_hashes, key.event_bindings, strict=True)
        ):
            start = (first_chunk + i) * stride
            candidates.append(
                (
                    (*scope, chunk_hash),
                    binding,
                    key.token_bytes[start : start + stride],
                )
            )
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_LOOKUP_BINDINGS,
                metadata={"candidates": candidates},
            )
        )

    def get_store_binding(self, key: ObjectKey) -> tuple[EventBinding, bytes] | None:
        """Return the retained descriptor and packed chunk tokens, or None."""
        with self._kv_event_lock:
            state = self._bound.get(_chunk_key(key))
            return (state.binding, state.token_bytes) if state is not None else None

    def _collect_binding(self, chunk: _ChunkKey) -> None:
        state = self._bound.get(chunk)
        if (
            state is not None
            and not state.pending
            and not self._residency.has_objects(chunk)
        ):
            del self._bound[chunk]

    def _promote_candidate(self, chunk: _ChunkKey, keep: bool = False) -> None:
        """Retain a resident chunk's LOOKUP candidate unless a binding wins.

        ``keep`` leaves it cached for the lookup's own load, which follows an
        eviction of the copy that was resident when the lookup arrived.
        """
        candidate = (
            self._lookup_candidates.get(chunk)
            if keep
            else self._lookup_candidates.pop(chunk, None)
        )
        if candidate is None:
            return
        current = self.find_event_profile(chunk[0], chunk[1])
        # A candidate checked under an earlier registration is stale.
        if candidate[0].profile == current and chunk not in self._bound:
            self._bound[chunk] = _BoundChunk(*candidate)

    def _sync_announcement(self, chunk: _ChunkKey, wrote: bool = False) -> None:
        """Publish the difference between a chunk's announcements and its state.

        Args:
            chunk: The chunk whose residency or binding may have changed.
            wrote: An L1 write just finished, so a CPU Stored record that aged
                out of the replay log is published again.
        """
        self._sync_medium(chunk, KV_EVENT_MEDIUM_CPU, wrote)
        self._sync_medium(chunk, KV_EVENT_MEDIUM_STORAGE)

    def _sync_medium(self, chunk: _ChunkKey, medium: str, wrote: bool = False) -> None:
        """Publish one medium's difference between announcement and state.

        A chunk is announced on a medium while it is committed there and
        bound, whichever came first. A replaced binding withdraws the old
        identities first.

        Args:
            chunk: The chunk whose residency or binding may have changed.
            medium: ``CPU`` (L1) or ``STORAGE`` (MP-local L2).
            wrote: A write to this medium just finished, so a Stored record
                that aged out of the replay log is published again.
        """
        if medium == KV_EVENT_MEDIUM_CPU:
            residency, announcements = self._residency, self._announced
        else:
            residency, announcements = self._l2_residency, self._announced_l2
        state = self._bound.get(chunk)
        committed = residency.is_committed(chunk)
        announced = announcements.get(chunk)
        if announced is not None:
            # An L2 copy outlives its binding (collected with L1, so a later
            # profile can rebind the chunk); the record keeps its identities.
            if state is None:
                current = medium == KV_EVENT_MEDIUM_STORAGE
            else:
                current = announced.binding == state.binding
            if committed and current:
                if not wrote or announced.seq >= self._kv_event_log[0].seq:
                    return
            else:
                del announcements[chunk]
                self._append_kv_event(
                    KV_EVENT_KIND_REMOVED, chunk, announced.binding, b"", medium
                )
        if not committed:
            return
        if state is None:
            self._kv_event_unbound_stores += wrote
            return
        announcements[chunk] = self._append_kv_event(
            KV_EVENT_KIND_STORED, chunk, state.binding, state.token_bytes, medium
        )

    def _append_kv_event(
        self,
        kind: str,
        chunk: _ChunkKey,
        binding: EventBinding,
        token_bytes: bytes,
        medium: str,
    ) -> KVEventRecord:
        """Append a sequenced record while holding the event lock."""
        record = KVEventRecord(
            seq=self._kv_event_next_seq,
            kind=kind,
            medium=medium,
            model_name=chunk[0],
            world_size=chunk[1],
            binding=binding,
            token_bytes=token_bytes,
        )
        self._kv_event_log.append(record)
        self._kv_event_next_seq += 1
        self._kv_event_lock.notify_all()
        return record

    def _record_kv_event_loss(self) -> None:
        """Wake subscribers even when the final eviction was dropped."""
        with self._kv_event_lock:
            dropped = self._ctx.event_bus.dropped_events_count()
            if dropped > self._kv_event_dropped:
                self._kv_event_dropped = dropped
                self._kv_event_lost_markers += 1
                self._residency.clear()
                self._l2_residency.clear()
                self._bound.clear()
                self._pending_stores.clear()
                self._lookup_candidates.clear()
                self._announced.clear()
                self._announced_l2.clear()
                # Skipping a sequence number leaves every earlier cursor behind
                # the log, which read_kv_events reports as loss.
                self._kv_event_log.clear()
                self._kv_event_next_seq += 1
                self._kv_event_lock.notify_all()
            # Read the drop count before the queue: later overflow stays detectable.
            self._discard_until_empty = self._ctx.event_bus.queue_depth() > 0

    def _record_kv_event(self, event: Event) -> None:
        """Join native bindings with committed residency into ordered records."""
        with self._kv_event_lock:
            if (
                self._discard_until_empty
                or self._ctx.event_bus.dropped_events_count() > self._kv_event_dropped
            ):
                self._record_kv_event_loss()
                return
            if event.event_type == EventType.MP_STORE_BINDINGS_RELEASED:
                transfer = event.metadata["transfer_key"]
                for chunk in self._pending_stores.pop(transfer, ()):
                    self._bound[chunk].pending.discard(transfer)
                    self._collect_binding(chunk)
                return
            if event.event_type == EventType.MP_LOOKUP_BINDINGS:
                profiles: dict[tuple[str, int], KVEventProfile | None] = {}
                for chunk, binding, packed in event.metadata["candidates"]:
                    scope = (chunk[0], chunk[1])
                    if scope not in profiles:
                        profiles[scope] = self.find_event_profile(*scope)
                    # A lookup checked before a re-registration must not
                    # replace a current candidate.
                    if binding.profile != profiles[scope]:
                        continue
                    self._lookup_candidates[chunk] = binding, packed
                    self._lookup_candidates.move_to_end(chunk)
                    # An L1 hit commits nothing, so bind a resident chunk now.
                    if self._residency.has_objects(chunk):
                        self._promote_candidate(chunk, keep=True)
                        self._sync_announcement(chunk)
                if len(self._lookup_candidates) > _LOOKUP_CANDIDATE_CACHE_SIZE:
                    while (
                        len(self._lookup_candidates) > _LOOKUP_CANDIDATE_CACHE_SIZE // 2
                    ):
                        self._lookup_candidates.popitem(last=False)
                return
            keys: list[ObjectKey] = event.metadata["keys"]
            if event.event_type in (
                EventType.L2_KEYS_STORED,
                EventType.L2_KEYS_DELETED,
            ):
                self._record_l2(event, keys)
                return
            l1_tag: str = event.metadata["l1_tag"]
            evicted = event.event_type == EventType.L1_KEYS_EVICTED
            # Ordered and distinct: a batch names a chunk once per rank and group.
            chunks: dict[_ChunkKey, None] = {}
            for key in keys:
                if evicted:
                    self._residency.evict(key, l1_tag)
                else:
                    self._residency.commit(key, l1_tag)
                chunks[_chunk_key(key)] = None
            for chunk in chunks:
                if evicted:
                    self._collect_binding(chunk)
                else:
                    self._promote_candidate(chunk)
                self._sync_announcement(chunk, wrote=not evicted)

    def _record_l2(self, event: Event, keys: list[ObjectKey]) -> None:
        """Apply an MP-local L2 store or delete while holding the lock."""
        if event.metadata["shared"]:
            return
        backend: str = event.metadata["backend"]
        deleted = event.event_type == EventType.L2_KEYS_DELETED
        chunks: dict[_ChunkKey, None] = {}
        for key in keys:
            if deleted:
                self._l2_residency.evict(key, backend)
            else:
                self._l2_residency.commit(key, backend)
            chunks[_chunk_key(key)] = None
        for chunk in chunks:
            self._sync_medium(chunk, KV_EVENT_MEDIUM_STORAGE, wrote=not deleted)
            if deleted:
                self._collect_binding(chunk)
