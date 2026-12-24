# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for prefetch admission."""

# Standard
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from itertools import pairwise
from unittest.mock import patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchPriority,
    PrefetchResult,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.internal_api import PEER_WRITER_TAG
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers import prefetch_controller
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    InFlightPrefetchRequest,
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    RetainPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from tests.v1.distributed.utils import single_row_spec


def wait_for_result(
    controller: PrefetchController, request_id: int, timeout: float = 5.0
) -> PrefetchResult | None:
    """Poll query_prefetch_result until it returns the request's result."""
    deadline = time.monotonic() + timeout
    while (result := controller.query_prefetch_result(request_id)) is None:
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.01)
    return result


def test_lookup_budget_reads_are_linear_in_a_burst() -> None:
    """A burst must account for outstanding lookups without quadratic reads."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
        )
        # Queue before start so all misses share a pass regardless of adapter timing.
        ids = []
        for i in range(8):
            key = ObjectKey(ObjectKey.IntHash2Bytes(i), "admission", 0, 0)
            ids.append(
                controller.submit_prefetch_request(single_row_spec([key], layout))
            )

        with patch.object(
            InFlightPrefetchRequest,
            "get_max_load_bytes",
            autospec=True,
            side_effect=InFlightPrefetchRequest.get_max_load_bytes,
        ) as reads:
            controller.start()
            stack.callback(controller.stop)
            for request_id in ids:
                result = wait_for_result(controller, request_id)
                assert result is not None
                assert result.l1_hit_count == result.l2_hit_count == 0
            assert 0 < reads.call_count <= len(ids)


@pytest.fixture
def slow_l2() -> Iterator[tuple[DramL1Manager, MockL2Adapter, PrefetchController]]:
    """An L1 and a running controller whose L2 holds ``_key(0)`` and ``_key(1)``."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        keys = [_key(0), _key(1)]
        objects = manager.reserve_write(keys, [False] * 2, _LAYOUT)
        buffers = [obj for _, obj in objects.values() if obj is not None]
        adapter.submit_store_task(keys, buffers)
        deadline = time.monotonic() + 5
        while adapter.debug_get_stored_object_count() < 2:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        manager.finish_write_and_delete(keys)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
        )
        controller.start()
        stack.callback(controller.stop)
        yield manager, adapter, controller


_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])


def _key(i: int) -> ObjectKey:
    return ObjectKey(ObjectKey.IntHash2Bytes(i), "admission", 0, 0)


def test_a_key_a_peer_is_writing_is_not_loaded_a_second_time(
    slow_l2, monkeypatch
) -> None:
    """A lookup that arrives during the write waits for it and hits L1, while
    a request for other keys is served meanwhile. The end of the write wakes
    the loop, which would otherwise sleep for the whole test."""
    monkeypatch.setattr(prefetch_controller, "PREFETCH_LOOP_POLL_TIMEOUT_MS", 60_000)
    manager, _, controller = slow_l2
    manager.reserve_write([_key(0)], [False], _LAYOUT, tag=PEER_WRITER_TAG)

    waiting = controller.submit_prefetch_request(single_row_spec([_key(0)], _LAYOUT))
    other = controller.submit_prefetch_request(single_row_spec([_key(1)], _LAYOUT))
    result = wait_for_result(controller, other)
    assert result is not None and result.l2_hit_count == 1
    assert controller.query_prefetch_result(waiting) is None

    manager.finish_write([_key(0)], tag=PEER_WRITER_TAG)
    result = wait_for_result(controller, waiting)
    assert result is not None
    assert (result.l1_hit_count, result.l2_hit_count) == (1, 0)


def test_a_cancelled_write_lets_the_waiting_request_load(slow_l2) -> None:
    manager, _, controller = slow_l2
    manager.reserve_write([_key(0)], [False], _LAYOUT, tag=PEER_WRITER_TAG)
    waiting = controller.submit_prefetch_request(single_row_spec([_key(0)], _LAYOUT))
    other = controller.submit_prefetch_request(single_row_spec([_key(1)], _LAYOUT))
    assert wait_for_result(controller, other) is not None  # so the first one waits
    assert controller.query_prefetch_result(waiting) is None

    manager.finish_write_and_delete([_key(0)], tag=PEER_WRITER_TAG)

    result = wait_for_result(controller, waiting)
    assert result is not None and result.l2_hit_count == 1


def test_a_request_waits_a_bounded_time_however_many_writes_follow(slow_l2) -> None:
    """A writer that starts the next key before it ends the last one cannot
    hold the request longer than one that never ends."""
    manager, _, controller = slow_l2
    keys = [_key(i) for i in range(40)]
    manager.reserve_write(keys[:1], [False], _LAYOUT, tag=PEER_WRITER_TAG)
    request = controller.submit_prefetch_request(single_row_spec(keys, _LAYOUT))

    done_at = None
    for current, following in pairwise(keys):
        manager.reserve_write([following], [False], _LAYOUT, tag=PEER_WRITER_TAG)
        manager.finish_write([current], tag=PEER_WRITER_TAG)
        if controller.query_prefetch_result(request) is not None:
            done_at = current
            break
        time.sleep(0.1)

    assert done_at is not None  # not held until the last write
    assert done_at != keys[0]  # but held by the first one


def test_an_abandoned_write_delays_only_the_requests_that_saw_it_start(
    slow_l2,
) -> None:
    """The limit counts from the start of the write, so one that never ends
    does not hold each later request for its key again."""
    manager, _, controller = slow_l2
    key = _key(2)  # not in L2 either, so it never becomes resident
    manager.reserve_write([key], [False], _LAYOUT, tag=PEER_WRITER_TAG)
    first = controller.submit_prefetch_request(single_row_spec([key], _LAYOUT))
    assert wait_for_result(controller, first, 0.5) is None
    assert wait_for_result(controller, first) is not None

    later = controller.submit_prefetch_request(single_row_spec([key], _LAYOUT))
    assert wait_for_result(controller, later, 0.5) is not None


def test_a_request_waits_for_no_writer_but_a_peer(slow_l2) -> None:
    """An engine that stores a long prompt would hold it for the whole limit."""
    manager, _, controller = slow_l2
    manager.reserve_write([_key(0)], [False], _LAYOUT, tag="storage_manager")

    request = controller.submit_prefetch_request(single_row_spec([_key(0)], _LAYOUT))

    result = wait_for_result(controller, request, 0.5)
    assert result is not None and result.l2_hit_count == 1


def test_a_request_does_not_wait_for_a_write_to_an_l1_it_may_not_read(slow_l2) -> None:
    manager, _, controller = slow_l2
    manager.reserve_write([_key(0)], [False], _LAYOUT, tag=PEER_WRITER_TAG)
    spec = replace(
        single_row_spec([_key(0)], _LAYOUT), allowed_l1_memory_tags=frozenset()
    )

    request = controller.submit_prefetch_request(spec)

    assert wait_for_result(controller, request, 0.5) is not None


def test_a_high_priority_request_does_not_wait_for_a_write(slow_l2) -> None:
    """Its lookup already holds read locks that expire."""
    manager, _, controller = slow_l2
    manager.reserve_write([_key(0)], [False], _LAYOUT, tag=PEER_WRITER_TAG)
    spec = replace(single_row_spec([_key(0)], _LAYOUT), priority=PrefetchPriority.HIGH)

    result = wait_for_result(controller, controller.submit_prefetch_request(spec), 0.5)

    assert result is not None and result.l2_hit_count == 1
