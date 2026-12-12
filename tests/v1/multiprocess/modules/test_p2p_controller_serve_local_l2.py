# SPDX-License-Identifier: Apache-2.0
"""P2PController serving peers from local L2 (``serve_local_l2``) over a real
StorageManager with a local mock L2 adapter."""

# Standard
from unittest.mock import MagicMock
import argparse
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    P2PConfig,
    add_p2p_args,
    parse_args_to_p2p_config,
)
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from tests.v1.distributed.utils import should_use_lazy_alloc, wait_until

if not torch_dev.is_available():
    pytest.skip(
        f"Requires available {torch_device_type} runtime", allow_module_level=True
    )

# First Party
from lmcache.v1.distributed.storage_manager import (  # noqa: E402
    StorageManager,
    l1_owners_of,
)

_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([100, 2, 512])], dtypes=[torch.bfloat16])


def _storage_manager(l2_bandwidth_gb: float = 10.0) -> StorageManager:
    """A DRAM L1 with one local mock L2."""
    return StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=128 * 1024 * 1024,
                    use_lazy=should_use_lazy_alloc(),
                    init_size_in_bytes=64 * 1024 * 1024,
                    align_bytes=0x1000,
                ),
                write_ttl_seconds=600,
                read_ttl_seconds=300,
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[
                    MockL2AdapterConfig(
                        max_size_gb=0.01, mock_bandwidth_gb=l2_bandwidth_gb
                    )
                ]
            ),
        )
    )


def _keys(n: int) -> list[ObjectKey]:
    return [
        ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0)
        for i in range(n)
    ]


def _store_in_l2_only(sm: StorageManager, keys: list[ObjectKey]) -> None:
    """Write the keys, wait until L2 holds them, then empty L1."""
    ret = sm.reserve_write(keys, _LAYOUT)
    sm.finish_write(list(ret), l1_owners_of(ret))
    (_, adapter) = sm.l2_adapters()[0]
    assert wait_until(
        lambda: all(
            adapter.debug_has_key(k)  # type: ignore[attr-defined]
            and sm.l1_managers()[0].is_key_evictable(k)
            for k in keys
        ),
        timeout=10.0,
    )
    sm.clear()


def _serve(sm: StorageManager, serve_local_l2: bool, keys: list[ObjectKey]):
    """Run one peer lookup to completion; return the controller, the
    addresses and how many queries answered None (pending) first."""
    ctx = MagicMock()
    ctx.storage_manager = sm
    controller = P2PController(
        ctx,
        P2PConfig(serve_local_l2=serve_local_l2),
        CoordinatorConfig(),
        instance_id="self",
    )
    task_id = controller.p2p_lookup_and_lock(keys, {0: _LAYOUT})
    pending = 0
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        addresses = controller.p2p_query_lookup_results(task_id)
        if addresses is not None:
            return controller, addresses, pending
        pending += 1
        time.sleep(0.01)
    raise AssertionError("peer lookup did not finish")


def test_serve_local_l2_flag_parses() -> None:
    parser = add_p2p_args(argparse.ArgumentParser())
    config = parse_args_to_p2p_config(parser.parse_args([]))
    assert config.serve_local_l2 is False
    assert parse_args_to_p2p_config(
        parser.parse_args(["--p2p-serve-local-l2"])
    ).serve_local_l2


def test_serve_local_l2_loads_l2_only_keys_into_l1_for_the_peer() -> None:
    """With serve_local_l2 a key held only in local L2 is loaded into the DRAM L1,
    locked, and returned as a valid address once the load ends (the query
    answers None until then); unlocking frees it from L1."""
    # 0.2 MB objects at 1 MB/s: the load takes long enough to be seen pending.
    sm = _storage_manager(l2_bandwidth_gb=0.001)
    try:
        keys = _keys(4)
        _store_in_l2_only(sm, keys)

        controller, addresses, pending = _serve(sm, True, keys)
        assert pending > 0
        assert all(a.is_valid() for a in addresses)
        _, objs = sm.unsafe_read(keys)
        assert [a.offset for a in addresses] == [o.shm_offset for o in objs]
        assert not any(sm.l1_managers()[0].is_key_evictable(k) for k in keys)

        # Loaded for the peer only: freed once the peer has read them.
        controller.p2p_unlock_objects(keys)
        found = sm.l1_managers()[0].reserve_read(keys)
        assert all(error != L1Error.SUCCESS for error, _ in found.values())
    finally:
        sm.close()


def test_serve_local_l2_mixes_l1_hits_l2_hits_and_misses() -> None:
    """L1 hits, L2-only hits and misses in one request keep request order."""
    sm = _storage_manager()
    try:
        keys = _keys(5)
        _store_in_l2_only(sm, keys[2:4])
        ret = sm.reserve_write(keys[:2], _LAYOUT)
        sm.finish_write(list(ret), l1_owners_of(ret))

        controller, addresses, _ = _serve(sm, True, keys)
        assert [a.is_valid() for a in addresses] == [True, True, True, True, False]
        _, objs = sm.unsafe_read(keys[:4])
        assert [a.offset for a in addresses[:4]] == [o.shm_offset for o in objs]
        controller.p2p_unlock_objects(keys[:4])
    finally:
        sm.close()


def test_without_serve_local_l2_l2_only_keys_are_misses() -> None:
    """Off by default: a peer lookup does not touch L2."""
    sm = _storage_manager()
    try:
        keys = _keys(4)
        _store_in_l2_only(sm, keys)

        _, addresses, _ = _serve(sm, False, keys)
        assert addresses == [TransferChannelAddress(offset=-1, size=0)] * len(keys)
    finally:
        sm.close()
