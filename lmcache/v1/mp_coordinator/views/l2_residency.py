# SPDX-License-Identifier: Apache-2.0
"""Fleet L2 residency as an ordered, chainable change stream.

The key directory knows which L2 objects exist, but a consumer outside
LMCache (a router's KV index) needs whole chunks it can chain into
prefixes: a chunk is announced only after its parent, re-stores are not
repeated, and a reader that falls behind can resynchronize from a
snapshot. This view derives that stream from admitted cache events.

Only fleet-shared L2 is exported: placements of adapters configured
``shared: true``, one scope ``pool:<backend>`` per adapter type, since
every server that mounts the pool can load its chunks. L2 private to one
server is read only by that server's engines and is left to the engines'
own KV events. Cache events name a backend by its adapter type only, so
a deployment must mount at most one shared pool per type: two pools of
one type would be merged, and a delete in one would withdraw the other's
copy. Events carry no adapter id, so this is not detected. Each scope
has its own sequence, starting at 1 for the empty state, so a reader can
ask for a snapshot as soon as it sees a positive sequence. Within a scope
a chunk is identified by its export target and ``chunk_hash``; stores
from several servers merge into one announcement, and a delete from any
of them withdraws it.

Engine-agnostic: records are LMCache types. Encoding them for a router
is an integration's job.

Limits of this first version:

- Export is opt-in per target. A target is a model name as in LMCache
  object keys (the engine's model path, not necessarily the served name)
  plus the exact identity tag set of its keys, since tags such as the KV
  dtype change the bytes behind a chunk hash. ``models`` lists the
  targets, each a name (keys without tags) or ``{"model": name, "tags":
  {tag: value}}`` with tag names as keys carry them, without the
  ``lmcache.tag.`` request prefix. The vLLM and SGLang MP connectors tag
  every key with ``kv_dtype`` (for example ``{"kv_dtype": "bf16"}``), so
  their targets need that tag. Keys of the same model with other tags,
  such as a request's ``lmcache.tag.revision``, are another namespace a
  router cannot tell apart from the configured one by token hashes, so
  they are not exported unless listed as their own target. The operator
  declares each listed model single-rank (``world_size`` 1) with one
  full-attention object group, because the directory cannot tell when a
  multi-object chunk is complete, and a hybrid model can store group 0
  alone. Unlisted targets are not tracked at all. As a safety net, an L2
  store of a listed target with another layout marks it unsupported: its
  announced chunks are withdrawn from every scope and it is ignored until
  the coordinator restarts. Salted chunks and chunks without full tokens
  or a known parent are skipped; :meth:`stats` counts all of these.
- Tokens and lineage come from the key directory, as :meth:`rebuild`
  reads them, never from the event: the directory has already applied the
  batch (views consume in class-name order, ``KeyDirectory`` first, which
  ``test_key_directory_consumes_each_batch_before_this_view`` in
  ``tests/v1/mp_coordinator/views/test_l2_residency.py`` guards) and
  drops token ids it cannot store. A placement still lacking them waits
  until a later store of the chunk (any tier) supplies them. A partial
  chunk never becomes full, so it is skipped rather than kept waiting.
- Event loss upstream (a batch the gate saw skipped, or an emitter's
  dropped events) is not visible to views, so a lost ``DELETE`` leaves the
  chunk announced, exactly as it stays in the key directory. Likewise
  a pool emptied outside LMCache sends no ``DELETE``, so its chunks stay
  announced.
- State is proportional to the listed targets' resident L2 chunks,
  including ones parked behind a parent that never arrives, plus up to
  ``log_size`` records for every pool that has held one of them. A pool
  outlives the servers that wrote to it, so its scope is kept while any
  of its chunks is.
- Nothing rebuilds the view after a checkpoint restore on its own: the
  consumer calls :meth:`rebuild` once before the event source starts.
"""

# Standard
from collections import Counter, deque
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from typing import TYPE_CHECKING
import sys
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey, Tier, validate_identity_tags
from lmcache.v1.mp_coordinator.api import (
    CacheEventBatch,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.views.base import View
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
    from lmcache.v1.mp_coordinator.discovery import Registry

logger = init_logger(__name__)

_CONFIG_KEY = "l2_residency"
_DEFAULT_LOG_SIZE = 65536

# An export target: model name and the sorted identity tags of its keys.
ExportTarget = tuple[str, tuple[tuple[str, str], ...]]
# (target, chunk_hash): chunk hashes include neither the model nor the tags.
_ChunkId = tuple[ExportTarget, bytes]


def _target_of(key: ObjectKey) -> ExportTarget:
    return key.model_name, tuple(sorted(key.identity.tags.items()))


def export_target(entry: object) -> ExportTarget:
    """Parse one export target as configured in ``models``.

    Args:
        entry: A model name (keys without identity tags) or
            ``{"model": name, "tags": {tag: value}}`` (keys with exactly
            those tags, named as keys carry them).

    Returns:
        ``(model_name, sorted (tag, value) pairs)``, comparable with
        :class:`L2ResidencyRecord`'s ``(model_name, tags)``.

    Raises:
        ValueError: If ``entry`` has another form or invalid tags.
    """
    model: object = entry
    tags: object = {}
    if isinstance(entry, Mapping) and set(entry) <= {"model", "tags"}:
        model, tags = entry.get("model"), entry.get("tags", {})
    if not isinstance(model, str) or not model or not isinstance(tags, Mapping):
        raise ValueError(
            f"{_CONFIG_KEY}.models entries must be a model name or "
            f'{{"model": name, "tags": {{tag: value}}}} (got {entry!r})'
        )
    validate_identity_tags(tags)
    return model, tuple(sorted(tags.items()))


def _scope_name(backend: str) -> str:
    return f"pool:{backend}"


def _has_lineage(token_offset: int, parent: bytes | None) -> bool:
    """A first chunk has offset 0; anywhere else, a missing parent is an
    unknown one, and rooting the chunk there would match wrong prefixes."""
    return token_offset == 0 or (token_offset > 0 and parent is not None)


class ResidencyChange(str, Enum):
    """Whether a record adds or withdraws a chunk."""

    STORED = "stored"
    REMOVED = "removed"


@dataclass(frozen=True)
class L2ResidencyRecord:
    """One change to a scope's chainable L2 chunks.

    Attributes:
        seq: The scope's sequence number after this change.
        change: Stored or removed.
        model_name: Model the chunk belongs to.
        tags: Sorted ``(name, value)`` identity tags of the chunk's keys;
            with ``model_name``, the export target.
        chunk_hash: ``ObjectKey.chunk_hash`` of the chunk.
        parent_hash: The preceding chunk's hash, ``None`` for a first
            chunk. Empty on removals.
        token_ids: The chunk's tokens. Empty on removals.
    """

    seq: int
    change: ResidencyChange
    model_name: str
    tags: tuple[tuple[str, str], ...]
    chunk_hash: bytes
    parent_hash: bytes | None = None
    token_ids: tuple[int, ...] = ()


@dataclass
class _Chunk:
    parent: bytes | None
    token_ids: tuple[int, ...]


class _Scope:
    """One scope's resident chunks, what was announced, and its change log."""

    def __init__(self, log_size: int) -> None:
        self.seq = 1
        self.resident: dict[_ChunkId, _Chunk] = {}
        self.announced: set[_ChunkId] = set()
        self.children: dict[_ChunkId, set[_ChunkId]] = {}
        self.log: deque[L2ResidencyRecord] = deque(maxlen=log_size)
        # Highest sequence dropped from the log; a reader behind it lost data.
        self.evicted_seq = 0


class L2Residency(View):
    """Derives per-scope L2 chunk residency from admitted cache events.

    Off unless ``extra_config["l2_residency"]`` is set: a mapping whose
    ``models`` lists the targets to export (see the module docstring for
    their form and the layout they must have) and whose optional
    ``log_size`` bounds each scope's retained change log.
    """

    def __init__(
        self,
        directory: KeyDirectory,
        chunk_size: int,
        models: Collection[str | Mapping[str, object]] = (),
        log_size: int = _DEFAULT_LOG_SIZE,
    ) -> None:
        """Build the view.

        Args:
            directory: The key directory, read by :meth:`rebuild` and for
                L2 stores that lack tokens or lineage.
            chunk_size: Tokens per exported chunk; other lengths are skipped.
            models: Targets to export, each a model name (keys without
                tags) or ``{"model": name, "tags": {tag: value}}`` (keys
                with exactly those tags), for single-rank models with one
                full-attention object group; empty derives nothing.
            log_size: Changes retained per scope for :meth:`read`.

        Raises:
            ValueError: If ``log_size`` is not positive or a ``models``
                entry is malformed.
        """
        if log_size <= 0:
            raise ValueError(f"log_size must be > 0 (got {log_size})")
        self._directory = directory
        self._chunk_size = chunk_size
        self._targets = frozenset(export_target(entry) for entry in models)
        self._enabled = bool(self._targets)
        self._log_size = log_size
        # Ingest calls consume; publisher threads call read and snapshot.
        self._lock = threading.Lock()
        self._scopes: dict[str, _Scope] = {}
        self._skipped: Counter[str] = Counter()
        self._unsupported: set[ExportTarget] = set()
        # chunk_hash -> (scope, target) placements waiting for the tokens
        # or lineage a later store of the chunk may bring.
        self._pending: dict[bytes, set[tuple[str, ExportTarget]]] = {}

    @classmethod
    def from_config(
        cls, config: "MPCoordinatorConfig", views: "Registry[View]"
    ) -> "L2Residency":
        """Build from ``extra_config["l2_residency"]``; absent means off.

        Args:
            config: The coordinator configuration.
            views: The registry, for the key directory.

        Raises:
            ValueError: If the section is set without a non-empty ``models``
                list of valid targets, or its ``log_size`` is not positive.
        """
        settings = config.extra_config.get(_CONFIG_KEY)
        if not isinstance(settings, Mapping):
            return cls(views.get(KeyDirectory), chunk_size=config.chunk_size)
        models = settings.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(
                f"{_CONFIG_KEY}.models must list the targets to export (got {models!r})"
            )
        return cls(
            views.get(KeyDirectory),
            chunk_size=config.chunk_size,
            models=models,
            log_size=int(settings.get("log_size", _DEFAULT_LOG_SIZE)),
        )

    @property
    def targets(self) -> frozenset[ExportTarget]:
        """The configured export targets (see :func:`export_target`)."""
        return self._targets

    @property
    def enabled(self) -> bool:
        """Whether this view derives residency."""
        return self._enabled

    @property
    def chunk_size(self) -> int:
        """Tokens per exported chunk."""
        return self._chunk_size

    def rebuild(self) -> None:
        """Load the key directory's current L2 chunks.

        Call once, before the event source starts, so restored placements
        are announced. Running it alongside ingest could re-add a placement
        deleted after the directory page was read.
        """
        if not self._enabled:
            return
        _, page = self._directory.list_keys(tier=Tier.L2, offset=0, limit=sys.maxsize)
        with self._lock:
            # Only shared placements are exported, as on the live path.
            keys = [
                key
                for key, placements in page.items()
                if any(p.shared for p in placements) and self._admit(key, store=True)
            ]
        hashes = [key.chunk_hash for key in keys]
        lineage = self._directory.get_chunk_lineage(hashes)
        tokens = self._directory.get_token_ids(hashes)
        with self._lock:
            for key, (token_offset, parent), token_ids in zip(
                keys, lineage, tokens, strict=True
            ):
                # A later key of the page may have marked the model.
                if _target_of(key) in self._unsupported:
                    continue
                for placement in page[key]:
                    if not placement.shared:
                        continue
                    self._store(
                        _scope_name(placement.backend),
                        _target_of(key),
                        key.chunk_hash,
                        token_ids,
                        token_offset,
                        parent,
                    )

    def consume(self, batch: CacheEventBatch) -> None:
        """Apply one admitted store or delete batch.

        Shared L2 batches change residency; a store on any tier, a private L2
        one included, can also supply tokens or lineage to a shared placement
        that waits for them. CONFIG batches have no effect. Ordering holds per
        emitter only: a STORE delivered after another server's DELETE of the
        same chunk re-adds it (stale credit until the next delete). Both are
        read from the key directory, as :meth:`rebuild` reads them, so live
        state matches a rebuild. Other L2 batches are ignored.

        Args:
            batch: A gate-admitted batch; ``access`` batches no-op.
        """
        if not self._enabled:
            return
        if batch.event_type == CacheEventType.DELETE:
            if batch.tier != Tier.L2 or not batch.shared:
                return
            scope = _scope_name(batch.backend)
            with self._lock:
                for entry in batch.entries:
                    key = entry.key.to_object_key()
                    if self._admit(key, store=False):
                        self._remove(scope, _target_of(key), key.chunk_hash)
            return
        if batch.event_type != CacheEventType.STORE:
            return
        exported = batch.tier == Tier.L2 and batch.shared
        with self._lock:
            if not exported and not self._pending:
                return
            entries = []
            for entry in batch.entries:
                key = entry.key.to_object_key()
                admitted = exported and self._admit(key, store=True)
                if admitted or key.chunk_hash in self._pending:
                    entries.append((key, admitted))
        if not entries:
            return
        # Read outside this view's lock: the directory has its own.
        hashes = [key.chunk_hash for key, _ in entries]
        tokens = self._directory.get_token_ids(hashes)
        lineage = self._directory.get_chunk_lineage(hashes)
        scope = _scope_name(batch.backend)
        with self._lock:
            for (key, admitted), token_ids, (token_offset, parent) in zip(
                entries, tokens, lineage, strict=True
            ):
                waiting = self._pending.pop(key.chunk_hash, set())
                # A placement already waiting is retried once, not twice.
                if admitted and _target_of(key) not in self._unsupported:
                    waiting.add((scope, _target_of(key)))
                for waiting_scope, target in waiting:
                    self._store(
                        waiting_scope,
                        target,
                        key.chunk_hash,
                        token_ids,
                        token_offset,
                        parent,
                    )

    def fence_instance(self, instance_id: str) -> None:
        """No-op: L2 bytes outlive the server that reported them.

        Args:
            instance_id: The fenced instance.
        """

    def scopes(self) -> list[str]:
        """Return every pool scope created so far, sorted.

        A scope stays listed, with its sequence, after its chunks are gone,
        and is created by a placement that still waits for tokens.
        """
        with self._lock:
            return sorted(self._scopes)

    def read(
        self, scope: str, after_seq: int
    ) -> tuple[list[L2ResidencyRecord], int, bool]:
        """Return a scope's changes after ``after_seq``.

        Args:
            scope: The scope to read.
            after_seq: The last sequence number the reader applied.

        Returns:
            ``(records, seq, lost)``: the retained changes after
            ``after_seq`` in order, the scope's current sequence, and
            whether changes the reader needs were already dropped from the
            log. When ``lost``, ``records`` still holds what is retained,
            which starts after the gap; resynchronize with :meth:`snapshot`.
        """
        with self._lock:
            state = self._scopes.get(scope)
            if state is None:
                return [], 1, False
            if after_seq >= state.seq or not state.log:
                return [], state.seq, False
            # The log holds consecutive sequences ending at state.seq, so
            # take the newest ones, not a scan from the oldest.
            newer = min(state.seq - after_seq, len(state.log))
            records = list(islice(reversed(state.log), newer))[::-1]
            return records, state.seq, after_seq < state.evicted_seq

    def snapshot(self, scope: str) -> tuple[int, list[L2ResidencyRecord]]:
        """Return a scope's announced chunks as stores, parents first.

        Args:
            scope: The scope to capture.

        Returns:
            ``(seq, records)``: the sequence the snapshot is consistent
            with and one stored record per announced chunk.
        """
        with self._lock:
            state = self._scopes.get(scope)
            if state is None:
                return 1, []
            records = []
            for chunk_id in self._parent_first(state):
                chunk = state.resident[chunk_id]
                records.append(
                    L2ResidencyRecord(
                        seq=state.seq,
                        change=ResidencyChange.STORED,
                        model_name=chunk_id[0][0],
                        tags=chunk_id[0][1],
                        chunk_hash=chunk_id[1],
                        parent_hash=chunk.parent,
                        token_ids=chunk.token_ids,
                    )
                )
            return state.seq, records

    def stats(self) -> dict[str, int]:
        """Return counts across scopes: ``resident``, ``announced``,
        ``pending``, ``unsupported_targets`` and ``skipped_<reason>``."""
        with self._lock:
            out = {
                "resident": sum(len(s.resident) for s in self._scopes.values()),
                "announced": sum(len(s.announced) for s in self._scopes.values()),
                "pending": sum(len(p) for p in self._pending.values()),
                "unsupported_targets": len(self._unsupported),
            }
            out.update({f"skipped_{k}": v for k, v in self._skipped.items()})
            return out

    # -- Internals (call with self._lock held) ---------------------------------

    def _admit(self, key: ObjectKey, store: bool) -> bool:
        """Whether ``key`` is exportable; an L2 store of an unsupported
        layout marks its model unsupported."""
        target = _target_of(key)
        if target not in self._targets or target in self._unsupported:
            return False
        if ObjectKey.WorldSizeFromKVRank(key.kv_rank) != 1 or key.object_group_id != 0:
            if store:
                self._mark_unsupported(target)
            return False
        if key.cache_salt:
            self._skipped["salted"] += 1
            return False
        return True

    def _mark_unsupported(self, target: ExportTarget) -> None:
        """Withdraw ``target`` from every scope, children first, and
        ignore it from now on."""
        logger.warning(
            "L2 residency: model %s with tags %s stores a multi-rank or "
            "multi-group layout; withdrawing it from the export",
            target[0],
            dict(target[1]),
        )
        self._unsupported.add(target)
        for state in self._scopes.values():
            for chunk_id in reversed(self._parent_first(state)):
                if chunk_id[0] == target:
                    state.announced.discard(chunk_id)
                    self._append(state, ResidencyChange.REMOVED, chunk_id)
            for chunk_id in [c for c in state.resident if c[0] == target]:
                del state.resident[chunk_id]
            for chunk_id in [c for c in state.children if c[0] == target]:
                del state.children[chunk_id]
        for chunk_hash in list(self._pending):
            waiting = self._pending[chunk_hash]
            waiting -= {p for p in waiting if p[1] == target}
            if not waiting:
                del self._pending[chunk_hash]

    def _store(
        self,
        scope: str,
        target: ExportTarget,
        chunk_hash: bytes,
        token_ids: tuple[int, ...],
        token_offset: int,
        parent: bytes | None,
    ) -> None:
        state = self._scopes.get(scope)
        if state is None:
            state = self._scopes[scope] = _Scope(self._log_size)
        chunk_id = (target, chunk_hash)
        if chunk_id in state.resident:
            return
        if len(token_ids) != self._chunk_size:
            self._skipped["no_full_tokens"] += 1
            if token_ids:
                return  # a partial chunk never becomes full: do not wait
        elif not _has_lineage(token_offset, parent):
            self._skipped["unknown_lineage"] += 1
        else:
            if token_offset == 0:
                parent = None
            state.resident[chunk_id] = _Chunk(parent, token_ids)
            if parent is not None:
                state.children.setdefault((target, parent), set()).add(chunk_id)
            self._announce(state, chunk_id)
            return
        self._pending.setdefault(chunk_hash, set()).add((scope, target))

    def _announce(self, state: _Scope, chunk_id: _ChunkId) -> None:
        """Announce ``chunk_id`` if its parent is announced, then every
        resident descendant it unblocks."""
        parent = state.resident[chunk_id].parent
        if parent is not None and (chunk_id[0], parent) not in state.announced:
            return
        stack = [chunk_id]
        while stack:
            current = stack.pop()
            state.announced.add(current)
            self._append(state, ResidencyChange.STORED, current)
            stack.extend(
                c
                for c in state.children.get(current, ())
                if c in state.resident and c not in state.announced
            )

    def _remove(self, scope: str, target: ExportTarget, chunk_hash: bytes) -> None:
        """Drop the chunk from ``scope``; its announced descendants are
        withdrawn but stay resident, to be announced again if the chunk
        returns."""
        waiting = self._pending.get(chunk_hash)
        if waiting is not None:
            waiting.discard((scope, target))
            if not waiting:
                del self._pending[chunk_hash]
        state = self._scopes.get(scope)
        if state is None:
            return
        chunk_id = (target, chunk_hash)
        chunk = state.resident.get(chunk_id)
        if chunk is None:
            return
        stack = [chunk_id] if chunk_id in state.announced else []
        while stack:
            current = stack.pop()
            state.announced.discard(current)
            self._append(state, ResidencyChange.REMOVED, current)
            stack.extend(
                c for c in state.children.get(current, ()) if c in state.announced
            )
        del state.resident[chunk_id]
        if chunk.parent is not None:
            siblings = state.children.get((target, chunk.parent))
            if siblings is not None:
                siblings.discard(chunk_id)
                if not siblings:
                    del state.children[(target, chunk.parent)]

    @staticmethod
    def _append(state: _Scope, change: ResidencyChange, chunk_id: _ChunkId) -> None:
        """Log one change to ``chunk_id``, which must still be resident."""
        state.seq += 1
        if len(state.log) == state.log.maxlen:
            state.evicted_seq = state.log[0].seq
        chunk = state.resident[chunk_id]
        stored = change == ResidencyChange.STORED
        state.log.append(
            L2ResidencyRecord(
                seq=state.seq,
                change=change,
                model_name=chunk_id[0][0],
                tags=chunk_id[0][1],
                chunk_hash=chunk_id[1],
                parent_hash=chunk.parent if stored else None,
                token_ids=chunk.token_ids if stored else (),
            )
        )

    @staticmethod
    def _parent_first(state: _Scope) -> list[_ChunkId]:
        """Return the announced chunks, each after its parent."""
        stack = [
            c
            for c in state.announced
            if (parent := state.resident[c].parent) is None
            or (c[0], parent) not in state.announced
        ]
        order: list[_ChunkId] = []
        while stack:
            current = stack.pop()
            order.append(current)
            stack.extend(
                c for c in state.children.get(current, ()) if c in state.announced
            )
        return order
