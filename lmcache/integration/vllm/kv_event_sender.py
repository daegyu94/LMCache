# SPDX-License-Identifier: Apache-2.0
"""Stand-in for PR 4 of #5932: the vLLM profile and STORE bindings.

It exists so that native records can be exercised end to end before PR 4
lands, and is replaced by PR 4. It covers one dense full-attention group.
"""

# Standard
from typing import TYPE_CHECKING
import os

# Third Party
from vllm import envs
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

# First Party
from lmcache.v1.common.custom_types import EventBinding, KVEventProfile

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig
    from vllm.v1.request import Request


def build_event_profile(vllm_config: "VllmConfig") -> KVEventProfile:
    """Name the hash contract of this engine's GPU KV events.

    Args:
        vllm_config: Engine configuration.

    Returns:
        A profile equal across engines that hash equal prompts equally.

    Raises:
        ValueError: The prefix-caching hash differs between processes.
    """
    cache_config = vllm_config.cache_config
    algorithm = cache_config.prefix_caching_hash_algo
    seed = os.environ.get("PYTHONHASHSEED")
    if seed is None and algorithm not in ("sha256", "sha256_cbor"):
        raise ValueError(
            f"LMCache KV events need PYTHONHASHSEED with the {algorithm} hash"
        )
    form = "uint64" if envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES else "bytes"
    return KVEventProfile(
        f"vllm:{algorithm}:{seed if seed is not None else 'default'}:{form}",
        cache_config.block_size,
    )


def build_event_bindings(
    request: "Request",
    profile: KVEventProfile,
    start: int,
    end: int,
    chunk_size: int,
) -> tuple[EventBinding, ...]:
    """Describe the chunks of ``[start, end)`` with the request's own hashes.

    Args:
        request: Scheduler request owning the hashes of its GPU events.
        profile: Profile registered by this engine's workers.
        start: First token of the range, a chunk boundary.
        end: End of the last chunk of the range.
        chunk_size: Tokens per LMCache chunk.

    Returns:
        One binding per chunk, or none for a request whose hashes cover more
        than its tokens (salt, LoRA, multimodal, embeddings or session), or
        that has not hashed the whole range yet.
    """
    if (
        request.cache_salt
        or request.lora_request is not None
        or request.mm_features
        or request.prompt_embeds is not None
        or getattr(request, "session_id", None) is not None
        or len(request.block_hashes) < end // profile.block_size
    ):
        return ()
    size = profile.block_size
    first = start // size
    hashes = tuple(
        maybe_convert_block_hash(h) for h in request.block_hashes[first : end // size]
    )
    parent = (
        maybe_convert_block_hash(request.block_hashes[first - 1]) if first else None
    )
    per_chunk = chunk_size // size
    bindings = []
    for i in range(0, len(hashes), per_chunk):
        bindings.append(EventBinding(profile, hashes[i : i + per_chunk], parent))
        parent = hashes[i + per_chunk - 1]
    return tuple(bindings)
