# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for store policy interface, DefaultStorePolicy and P2PStorePolicy.

Tests are written against the StorePolicy contract defined in store_policy.py.
"""

# Standard
from typing import cast
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers import p2p_store_policy
from lmcache.v1.distributed.storage_controllers.store_policy import (
    DefaultStorePolicy,
    create_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.mp_observability.event import EventType

# =============================================================================
# Helpers
# =============================================================================


def make_object_key(chunk_id: int, store_to: object = None) -> ObjectKey:
    """Create a test ObjectKey, optionally of a request that names a peer."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
        extra_attributes=(
            {"lmcache.p2p.store_to": store_to} if store_to is not None else None
        ),
    )


def make_descriptor(index: int) -> L2AdapterDescriptor:
    """Create an L2AdapterDescriptor for testing."""
    config = MockL2AdapterConfig(max_size_gb=1.0, mock_bandwidth_gb=10.0)
    return L2AdapterDescriptor(index=index, config=config)


# =============================================================================
# DefaultStorePolicy Tests
# =============================================================================


class TestDefaultStorePolicyTargets:
    """Test DefaultStorePolicy.select_store_targets behavior."""

    def test_single_adapter_all_keys(self):
        """All keys should be sent to the single adapter."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0)]

        result = policy.select_store_targets(keys, adapters)

        assert 0 in result
        assert result[0] == keys

    def test_multiple_adapters_all_keys_to_each(self):
        """All keys should be sent to every adapter."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0), make_descriptor(1)]

        result = policy.select_store_targets(keys, adapters)

        assert len(result) == 2
        assert result[0] == keys
        assert result[1] == keys

    def test_empty_adapters_returns_empty(self):
        """No adapters means no store targets."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(0)]

        result = policy.select_store_targets(keys, [])

        assert result == {}

    def test_empty_keys_returns_empty_lists(self):
        """Empty keys list should produce empty lists for each adapter."""
        policy = DefaultStorePolicy([])
        adapters = [make_descriptor(0)]

        result = policy.select_store_targets([], adapters)

        assert 0 in result
        assert result[0] == []

    def test_returns_copies_not_references(self):
        """Returned lists should be independent copies of the input."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(0)]
        adapters = [make_descriptor(0)]

        result = policy.select_store_targets(keys, adapters)

        # Mutating the result should not affect the input
        result[0].append(make_object_key(99))
        assert len(keys) == 1


class TestDefaultStorePolicyDeletions:
    """Test DefaultStorePolicy.select_l1_deletions behavior."""

    def test_never_deletes(self):
        """DefaultStorePolicy should never delete from L1."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(i) for i in range(5)]

        result = policy.select_l1_deletions(keys, make_descriptor(0))

        assert result == []

    def test_empty_keys_returns_empty(self):
        """Empty input should return empty output."""
        policy = DefaultStorePolicy([])

        result = policy.select_l1_deletions([], make_descriptor(0))

        assert result == []


# =============================================================================
# P2PStorePolicy Tests
# =============================================================================

_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
_LOCAL_CXL = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)


class _StubL1:
    """The part of an L1 manager a store policy reads."""

    def __init__(self, tags: MemoryTags, used_bytes: int, total_bytes: int = 1000):
        self._tags = tags
        self._usage = (used_bytes, total_bytes)

    def get_memory_tags(self) -> MemoryTags:
        return self._tags

    def get_memory_usage(self) -> tuple[int, int]:
        return self._usage


def make_peer_descriptor(
    index: int,
    write_enabled: bool = True,
    threshold: float = 0.7,
    instance_id: str | None = None,
    rpc_address: str | None = None,
    transfer_address: str | None = None,
) -> L2AdapterDescriptor:
    """Create the descriptor of a P2P adapter for one peer."""
    config = P2PL2AdapterConfig(
        peer_mq_server_url=f"grpc://{rpc_address or f'10.0.0.{index}:5555'}",
        peer_transfer_channel_server_url=transfer_address or f"10.0.0.{index}:7600",
        write_enabled=write_enabled,
        write_l1_usage_threshold=threshold,
        peer_instance_id=f"node{index}" if instance_id is None else instance_id,
    )
    return L2AdapterDescriptor(index=index, config=config)


def make_p2p_policy(used_bytes: int, tags: MemoryTags = _LOCAL_DRAM):
    """Create the registered ``p2p`` policy over one L1 of 1000 bytes."""
    l1_manager = cast(L1ManagerInterface, _StubL1(tags, used_bytes))
    return create_store_policy("p2p", [l1_manager])


class TestP2PStorePolicyTargets:
    """Test where P2PStorePolicy sends newly written keys."""

    @pytest.mark.parametrize(
        ("used_bytes", "threshold", "stored_to_peer"),
        [
            pytest.param(699, 0.7, False, id="below-the-threshold"),
            pytest.param(700, 0.7, True, id="at-the-threshold"),
            pytest.param(950, 0.7, True, id="above-the-threshold"),
            pytest.param(600, 0.5, True, id="the-adapters-own-threshold-counts"),
        ],
    )
    def test_peer_gets_keys_only_from_the_usage_threshold_on(
        self, used_bytes: int, threshold: float, stored_to_peer: bool
    ):
        """Objects stay local while the DRAM L1 has room; other adapters get
        every key either way."""
        policy = make_p2p_policy(used_bytes)
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0), make_peer_descriptor(1, threshold=threshold)]

        targets = policy.select_store_targets(keys, adapters)

        assert targets[0] == keys
        assert (targets.get(1) == keys) is stored_to_peer
        assert set(targets) == ({0, 1} if stored_to_peer else {0})

    def test_write_disabled_peer_never_gets_keys(self):
        """A peer this server only reads from gets no store task at all."""
        policy = make_p2p_policy(used_bytes=1000)
        keys = [make_object_key(0)]

        targets = policy.select_store_targets(
            keys, [make_peer_descriptor(0, write_enabled=False)]
        )

        assert targets == {}

    def test_write_enabled_peers_take_turns(self):
        """Each store task goes to exactly one peer, rotating over the peers
        that accept writes."""
        policy = make_p2p_policy(used_bytes=900)
        adapters = [
            make_peer_descriptor(0),
            make_peer_descriptor(1, write_enabled=False),
            make_peer_descriptor(2),
        ]

        chosen = [
            sorted(policy.select_store_targets([make_object_key(i)], adapters))
            for i in range(4)
        ]

        assert chosen == [[0], [2], [0], [2]]

    def test_without_a_local_dram_l1_no_peer_is_chosen(self):
        """Only the local DRAM L1 is transferable to a peer."""
        policy = make_p2p_policy(used_bytes=1000, tags=_LOCAL_CXL)

        targets = policy.select_store_targets(
            [make_object_key(0)], [make_peer_descriptor(0)]
        )

        assert targets == {}

    def test_named_peer_gets_the_keys_below_the_threshold(self):
        """A request that names a peer has its keys stored there at once; a
        batch can mix requests that name different peers or none."""
        policy = make_p2p_policy(used_bytes=0)
        to_1, to_2, local = (
            make_object_key(0, "node1"),
            make_object_key(1, "node2"),
            make_object_key(2),
        )
        adapters = [
            make_descriptor(0),
            make_peer_descriptor(1),
            make_peer_descriptor(2),
        ]

        targets = policy.select_store_targets([to_1, to_2, local], adapters)

        assert targets == {0: [to_1, to_2, local], 1: [to_1], 2: [to_2]}

    def test_named_peer_replaces_the_turn_above_the_threshold(self):
        """Above the threshold only the keys without a named peer rotate."""
        policy = make_p2p_policy(used_bytes=900)
        named, other = make_object_key(0, "node1"), make_object_key(1)

        targets = policy.select_store_targets(
            [named, other], [make_peer_descriptor(0), make_peer_descriptor(1)]
        )

        assert targets == {0: [other], 1: [named]}

    def test_named_peer_whose_turn_it_is_gets_both_kinds_of_keys(self):
        policy = make_p2p_policy(used_bytes=900)
        named, other = make_object_key(0, "node0"), make_object_key(1)

        targets = policy.select_store_targets([named, other], [make_peer_descriptor(0)])

        assert targets == {0: [named, other]}

    def test_peer_can_be_named_by_its_ip(self):
        policy = make_p2p_policy(used_bytes=0)
        key = make_object_key(0, "10.0.0.1")
        adapters = [make_peer_descriptor(0), make_peer_descriptor(1)]

        assert policy.select_store_targets([key], adapters) == {1: [key]}

    def test_ip_of_a_restarted_peer_means_its_new_instance(self):
        """The old instance stays listed for a while after a restart, with an
        older adapter index. The RPC port changes, the transfer address is
        configured and stays."""
        policy = make_p2p_policy(used_bytes=0)
        key, url = make_object_key(0, "10.0.0.9"), "10.0.0.9:7600"
        adapters = [
            make_peer_descriptor(4, rpc_address="10.0.0.9:46003", transfer_address=url),
            make_peer_descriptor(3, rpc_address="10.0.0.9:32891", transfer_address=url),
        ]

        assert policy.select_store_targets([key], adapters) == {4: [key]}

    def test_ip_shared_by_two_servers_names_neither(self):
        """The IP does not say which one; their instance ids still do."""
        policy = make_p2p_policy(used_bytes=0)
        by_ip, by_id = make_object_key(0, "10.0.0.9"), make_object_key(1, "node1")
        adapters = [
            make_peer_descriptor(0, rpc_address="10.0.0.9:5555"),
            make_peer_descriptor(1, rpc_address="10.0.0.9:5556"),
        ]

        targets = policy.select_store_targets([by_ip, by_id], adapters)

        assert targets == {1: [by_id]}

    @pytest.mark.parametrize("peers", [[], [0]], ids=["no-peer", "other-peer"])
    def test_keys_that_name_no_usable_peer_are_reported(
        self, peers: list[int], monkeypatch: pytest.MonkeyPatch
    ):
        """One event lists them; keys without a name or with a known one are
        not reported."""
        bus = MagicMock()
        monkeypatch.setattr(p2p_store_policy, "get_event_bus", lambda: bus)
        policy = make_p2p_policy(used_bytes=0)
        gone = [make_object_key(0, "gone"), make_object_key(1, "10.9.9.9")]
        adapters = [make_peer_descriptor(i) for i in peers]
        known = [make_object_key(2, f"node{i}") for i in peers]

        policy.select_store_targets([*gone, *known, make_object_key(3)], adapters)
        policy.select_store_targets([*known, make_object_key(3)], adapters)

        (call,) = bus.publish.call_args_list
        event = call.args[0]
        assert event.event_type == EventType.P2P_STORE_TO_UNMATCHED
        assert event.metadata == {"keys": gone}

    @pytest.mark.parametrize("store_to", ["gone", "node1", 7, ["node0"]])
    def test_keys_that_name_no_usable_peer_stay_local(self, store_to: object):
        """An unknown peer, one that writes are disabled for, or a malformed
        name. On the named node itself its own name matches no peer, so a KV
        that was just copied there is not moved on when the node runs full."""
        policy = make_p2p_policy(used_bytes=900)
        adapters = [
            make_peer_descriptor(0),
            make_peer_descriptor(1, write_enabled=False),
        ]

        targets = policy.select_store_targets([make_object_key(0, store_to)], adapters)

        assert targets == {}


class TestP2PStorePolicyDeletions:
    """Test which L1 copies P2PStorePolicy drops after a store."""

    @pytest.mark.parametrize(
        ("adapter", "deleted"),
        [
            pytest.param(make_peer_descriptor(0), True, id="write-enabled-peer"),
            pytest.param(
                make_peer_descriptor(0, write_enabled=False),
                False,
                id="write-disabled-peer",
            ),
            pytest.param(make_descriptor(0), False, id="other-adapter"),
        ],
    )
    def test_local_copy_is_dropped_only_after_a_store_into_a_peer(
        self, adapter: L2AdapterDescriptor, deleted: bool
    ):
        policy = make_p2p_policy(used_bytes=900)
        keys = [make_object_key(i) for i in range(2)]

        result = policy.select_l1_deletions(keys, adapter)

        assert result == (keys if deleted else [])

    @pytest.mark.parametrize(
        ("used_bytes", "named_deleted"), [(699, False), (700, True)]
    )
    def test_named_peer_holds_the_only_copy_from_the_usage_threshold_on(
        self, used_bytes: int, named_deleted: bool
    ):
        """Below the threshold both nodes keep a key its request sent to a
        peer. A key that names no peer was moved, so it always goes."""
        policy = make_p2p_policy(used_bytes=used_bytes)
        named, moved = make_object_key(0, "node0"), make_object_key(1)

        result = policy.select_l1_deletions([named, moved], make_peer_descriptor(0))

        assert result == ([named, moved] if named_deleted else [moved])

    def test_empty_name_does_not_match_a_peer_without_an_id(self):
        """An empty name is no name: the key was moved, so it is dropped."""
        policy = make_p2p_policy(used_bytes=900)
        key, peer = make_object_key(0, ""), make_peer_descriptor(0, instance_id="")

        assert policy.select_store_targets([key], [peer]) == {0: [key]}
        assert policy.select_l1_deletions([key], peer) == [key]
