# SPDX-License-Identifier: Apache-2.0
"""
Store policy for a server that extends its DRAM with P2P peers.

Objects stay in the local DRAM L1 while it has room. Once its usage reaches a
threshold, a newly written object is stored into one peer's L1 instead and its
local copy is dropped. L2 adapters that are not P2P adapters are treated as by
the default policy.

A request can also name the peer that will read its KV next, such as the decode
node of a disaggregated prefill. Its objects are stored there as soon as they
are written, whatever the usage. The local copy stays unless the usage has
reached the threshold.
"""

# Standard
from urllib.parse import urlsplit

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.store_policy import (
    StorePolicy,
    register_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus

# The L1 whose objects a P2P adapter can transfer: the local DRAM L1.
_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)

# Request config naming the peer to store the KV into: its instance id or IP.
_STORE_TO_KEY = "lmcache.p2p.store_to"


def _peer_write_config(adapter: L2AdapterDescriptor) -> P2PL2AdapterConfig | None:
    """Return the adapter's config when it stores objects into a peer."""
    config = adapter.config
    if isinstance(config, P2PL2AdapterConfig) and config.write_enabled:
        return config
    return None


def _find_named_peer(
    name: object, peers: list[tuple[int, P2PL2AdapterConfig]]
) -> int | None:
    """Return the adapter index of the peer with instance id or IP ``name``."""
    for index, config in peers:
        if config.peer_instance_id == name:
            return index
    at_ip = [
        (index, config.peer_transfer_channel_server_url)
        for index, config in peers
        if urlsplit(config.peer_mq_server_url).hostname == name
    ]
    # A restarted server is listed next to its old instance for a while. Its RPC
    # port changes, its configured transfer address does not. Different transfer
    # addresses are different servers on one host, and the IP does not say which
    # one is meant.
    if len({url for _, url in at_ip}) != 1:
        return None
    return max(index for index, _ in at_ip)


class P2PStorePolicy(StorePolicy):
    """
    Keep objects local below a DRAM usage threshold, store them into a peer
    above it.

    An object goes to at most one peer: the one its request names, else the
    write-enabled P2P adapters take turns. A P2P adapter with writes disabled
    never gets a task.

    Args:
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order. The one with local DRAM memory tags is the
            L1 whose usage is compared with the threshold.
    """

    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None:
        super().__init__(l1_managers)
        self._local_dram_l1 = next(
            (m for m in l1_managers if m.get_memory_tags() == _LOCAL_DRAM), None
        )
        self._next_peer = 0

    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Send the keys to every non-P2P adapter, and to the write-enabled
        peer their request names or, above the usage threshold, to one of them.

        Args:
            keys: Keys that were just written to L1.
            adapters: Descriptors of available L2 adapters.

        Returns:
            Mapping from adapter index to the keys to store there. Keys whose
            request names no peer go to one only when the local DRAM L1's
            used fraction is at or above that adapter's
            ``write_l1_usage_threshold``. Keys that name an unknown or
            write-disabled peer, or an IP that several servers share, go to
            none and are reported as ``P2P_STORE_TO_UNMATCHED``.
        """
        targets = {
            ad.index: list(keys)
            for ad in adapters
            if not isinstance(ad.config, P2PL2AdapterConfig)
        }
        peers = [
            (ad.index, config)
            for ad in adapters
            if (config := _peer_write_config(ad)) is not None
        ]
        if self._local_dram_l1 is None:
            return targets

        unnamed = []
        unmatched = []
        for key in keys:
            name = key.extra_attributes.get(_STORE_TO_KEY)
            if not name:
                unnamed.append(key)
                continue
            named_peer = _find_named_peer(name, peers)
            if named_peer is None:
                unmatched.append(key)
            else:
                targets.setdefault(named_peer, []).append(key)
        if unmatched:
            get_event_bus().publish(
                Event(
                    event_type=EventType.P2P_STORE_TO_UNMATCHED,
                    metadata={"keys": unmatched},
                )
            )
        if not peers:
            return targets

        peer_index, peer_config = peers[self._next_peer % len(peers)]
        if unnamed and self._is_above_threshold(self._local_dram_l1, peer_config):
            self._next_peer += 1
            targets.setdefault(peer_index, []).extend(unnamed)
        return targets

    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Drop the local copies of keys moved to a peer to make room.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            When ``adapter`` stores into a peer, the keys whose request names
            no peer, plus the named ones when the local DRAM L1's used
            fraction is now at or above the adapter's
            ``write_l1_usage_threshold``; otherwise none.
        """
        config = _peer_write_config(adapter)
        if config is None or self._local_dram_l1 is None:
            return []
        if self._is_above_threshold(self._local_dram_l1, config):
            return list(keys)
        return [key for key in keys if not key.extra_attributes.get(_STORE_TO_KEY)]

    @staticmethod
    def _is_above_threshold(l1: L1ManagerInterface, config: P2PL2AdapterConfig) -> bool:
        """Return whether ``l1`` is used up to the adapter's threshold."""
        used_bytes, total_bytes = l1.get_memory_usage()
        return used_bytes >= config.write_l1_usage_threshold * total_bytes


register_store_policy("p2p", P2PStorePolicy)
