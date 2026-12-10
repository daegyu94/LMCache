# SPDX-License-Identifier: Apache-2.0
"""vLLM KV-event wire encoding for the coordinator's L2 residency streams.

The coordinator's ``L2ResidencyPublisher`` (``lmcache.v1.mp_coordinator.
controllers.l2_residency_publisher``) keeps its streams engine-agnostic and
takes this function as ``MPCoordinatorConfig.l2_residency_encoder``;
``lmcache coordinator --l2-residency-wire vllm`` sets it.

A payload is vLLM's ``KVEventBatch`` array ``[ts, events,
data_parallel_rank, publisher_id]``: the rank stays ``None``, and the
fourth element, which vLLM's decoder ignores, carries the publisher id
these streams' readers reload on.
"""

# Standard
from collections.abc import Sequence
import time

# Third Party
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
import msgspec

# First Party
from lmcache.v1.common.utils import CacheEvent, CacheRemoveEvent

_ENCODER = msgspec.msgpack.Encoder()


def encode_kv_event_batch(
    events: Sequence[CacheEvent], clear: bool, publisher_id: bytes
) -> bytes:
    """Encode one batch of block events as a vLLM ``KVEventBatch`` payload.

    Args:
        events: Engine-agnostic block stores and removals, in order.
        clear: Start the batch with ``AllBlocksCleared`` (a snapshot's first
            payload).
        publisher_id: The stream's current publisher id.

    Returns:
        The msgpack payload a vLLM KV-event subscriber decodes.
    """
    out: list[KVCacheEvent] = [AllBlocksCleared()] if clear else []
    for event in events:
        if isinstance(event, CacheRemoveEvent):
            out.append(
                BlockRemoved(block_hashes=event.block_hashes, medium=event.medium)
            )
            continue
        out.append(
            BlockStored(
                block_hashes=event.block_hashes,
                parent_block_hash=event.parent_block_hash,
                token_ids=event.token_ids,
                block_size=event.block_size,
                lora_id=event.lora_id,
                medium=event.medium,
                lora_name=event.lora_name,
            )
        )
    return _ENCODER.encode([time.time(), out, None, publisher_id])
