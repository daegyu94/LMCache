# Committed CPU residency

`KVEventModule` publishes a chunk only after every required `(kv_rank,
object_group_id)` has a committed readable L1 copy. `CommittedKVResidency`
tracks L1 owners per `ObjectKey`. The registration's object groups and shard
replication describe the required set: one object per distinct DCP shard in
each TP-replicated group, or one per rank for an unreplicated group. Residency
and lookup share `get_kv_worker_ids` to enumerate those keyed workers within
the key's encoded world size. Neither subscriber count nor the number of ranks
observed so far proves completeness.

All projection and announcement changes run under the module's event lock.
`L1_WRITE_FINISHED` and `L1_WRITE_FINISHED_AND_READ_RESERVED` add committed
owners. `L1_KEYS_EVICTED` removes only the named L1 owner. Reservations, token
bindings, and GPU STORE submission do not establish residency. Missing or empty
registered geometry cannot establish readiness. The registry returns the group IDs and their shard
replication under one lock. Each chunk is evaluated with one registration
even if a worker is reaped or registers a new layout during an eviction batch.

For each `(model_name, world_size, cache_salt, identity_tags, chunk_hash)`:

| Change | Published event |
| --- | --- |
| All required objects become readable and a binding is known | Stored |
| Duplicate write or another readable copy, with Stored still retained | None |
| One L1 copy disappears while another holds the same object | None |
| The final copy of any required object disappears | Removed, once |
| The missing object is committed again | Stored |

Different L1 managers may supply different required objects. Distinct models,
world sizes, salts, identity tags, and object groups cannot satisfy each other's
requirements. Completeness probes preserve the incoming key's identity, so a
pinned revision or other `lmcache.tag.*` value does not hide a committed chunk.
Owner entries disappear when their last copy is evicted. Announcement state
disappears when a chunk loses readiness. The LOOKUP candidate cache and the event
log are bounded.

A new commit refreshes a complete chunk whose Stored record aged out of the
bounded replay log. This preserves re-announcement for a lagging subscriber;
duplicate commits within the retained history remain suppressed. A truncated
log still reports loss, and no full resident-state snapshot is provided.

EventBus loss invalidates ownership, bindings and announcement state, empties the
log and skips a sequence number, which every earlier cursor reads as loss. Recovery reads the drop count before checking whether the queue is
empty. If a producer refilled the queue during loss notification, the module
discards queued events through an observed empty boundary, including the final
event that establishes that boundary. Any overflow after that observation has
a newer count and triggers another reset. A surviving queued completion cannot
reconstruct readiness across a dropped eviction. Every required object must
subsequently report a committed copy, and the chunk must be bound again, before
another Stored is emitted.

## Native records

A record carries the chunk's `EventBinding` (registered profile, ordered engine
block hashes, parent of the first block) and, for Stored, its packed tokens.
The server never derives or converts an engine hash. `_sync_announcement`
compares what a chunk last announced with its current binding and residency
and publishes the difference, so either may arrive first:

| Change | Published |
| --- | --- |
| A bound chunk commits its last required object | Stored |
| A STORE or LOOKUP binds a chunk that is already committed | Stored |
| A committed chunk's binding is replaced (see below) | Removed(old), Stored(new) |
| A required object's final copy disappears | Removed, with the identities its Stored announced |

The announcement keeps its Stored record, so a Removed repeats those identities
even after the binding itself was collected or replaced.

Bindings come from two operations, each before its writes can finish:

| Operation | Chunks it binds |
| --- | --- |
| LMCache-driven STORE | the complete chunks it is about to write |
| LOOKUP | the range it looks up: loaded from a shared L2 or a P2P peer, or already in L1 |

A binding is not residency: a lookup that misses, or a load that completes only
some of a chunk's required objects, publishes no record. A temporary prefetch
copy (`skip_l1`, which `--enable-p2p-write` selects) is announced when admitted
and removed when its reader releases it.

A chunk that commits without a binding is counted in `unbound_stores` and is
not announced until a binding arrives. This applies to an engine-driven STORE,
a qstore plugin store, a P2P peer write on the receiving server, a warm prefetch
(`POST /cache/prefetches`), a load submitted by the CacheBlend lookup, and any
request whose sender supplies no bindings. There is no fallback to LMCache
chunk hashes: a router cannot match them with the engine's GPU events.

A subscription names a model, world size and profile and receives only their
records. It is rejected with `INVALID_ARGUMENT` if the scope's live workers
registered another profile. A scope without a registered profile is accepted,
because after a server restart the scheduler can reconnect before its workers.

Limits:

- Bindings require unsalted requests. Chunks that differ only in identity tags
  can carry equal engine hashes; the subscriber then sees one chunk, and
  removing either withdraws it. This can hide a placement but not invent one.
- A descriptor that a STORE retained under an earlier profile is not replaced
  when workers re-register under another one while the chunk stays in L1.
- Replay covers the bounded log. A live placement whose record aged out is
  announced again only by a later commit.

These are the residency and native-record steps of
[issue #5932](https://github.com/LMCache/LMCache/issues/5932).

## Native binding lifetime

An LMCache-driven STORE can carry one immutable `EventBinding` per complete
chunk. Each descriptor supplies the registered profile, ordered native block
hashes and the first block's parent. Its token payload is the corresponding
slice of the request's packed token bytes. Registration admits a single
full-attention address space.

A salted request can continue storing KV with empty bindings. A STORE that
supplies native bindings must be unsalted. The server checks the whole batch against the worker registration and retained
descriptors before reserving L1, touching the session or copying KV. The same
descriptor can be submitted by overlapping transfers. A descriptor lives while
any STORE still references it or any rank/group has a readable L1 owner in
that model, world, salt and tag scope. A STORE with no reservations releases
only its own reference on return. A STORE with reservations keeps its reference
until its stream-ordered host callback runs. That callback releases the binding
after `finish_write` queues the L1 notifications, or after `abort_write` drops
the reservations from a failed copy. A retry sees the original descriptor until
then. Event loss drops
pending and retained bindings together with the residency projection.
Admission rejects supplied bindings while loss recovery is discarding queued
events, since a release could otherwise be discarded without its reservation.

A LOOKUP can carry the same descriptors for its looked-up complete chunks,
from `start // chunk_size` to the last complete chunk of
`[0, min(end, num_tokens))`, because a prefetch can commit
chunks to L1 that this server's engine never stored: copies loaded from a
shared L2 or a P2P peer. The server checks them against the scope's
registered profile before the lookup publishes events, touches the session or
submits a prefetch, and rejects a salted key, a scope without a profile, a
count that does not match the range, or a broken chain. Accepted descriptors
are only candidates with no reservation. They are queued on the event bus
before the prefetch is submitted, so an L1 write or eviction queued earlier
cannot consume them, and are kept in a bounded LRU cache. When a
chunk commits to L1 and has no retained descriptor, its candidate becomes the
retained descriptor and then lives like a STORE's. A chunk already in L1 takes it
at once, because an L1 hit commits nothing; the candidate also stays cached for
the lookup's own load if that copy is evicted first. A candidate whose profile no
longer matches the scope's registration (the workers re-registered under
another profile) is dropped instead. Once retained, a LOOKUP's descriptor is
never replaced, like a STORE's: after such a re-registration it stays until
the chunk leaves L1, and the profile change is left to the engine sender as
for STORE. A retained descriptor always
wins over a candidate, so a LOOKUP never conflicts with a STORE. Because a
candidate holds no reservation, an abandoned, replaced or failed lookup leaves
nothing to release; a candidate whose chunk never commits ages out. Any commit
of the chunk consumes its candidate, so if another prefetch commits it first
and the chunk then leaves L1, this lookup's later load commits it without a
descriptor: its events are missing, never wrong.
