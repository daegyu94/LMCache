# SPDX-License-Identifier: Apache-2.0
"""Two same-type L2 adapters stay separate placements in the key directory."""

# Standard
from collections.abc import Callable
from pathlib import Path
import json
import time

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, Tier
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.mp_coordinator.api import CacheEventBatch
from lmcache.v1.mp_coordinator.cache_events import CacheEventSink, CacheEventSubscriber
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus


class _DirectorySink(CacheEventSink):
    """Feeds emitted batches straight into a key directory."""

    def __init__(self, directory: KeyDirectory) -> None:
        self._directory = directory

    def publish(self, batches: list[CacheEventBatch]) -> None:
        for batch in batches:
            self._directory.consume(batch)


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5.0
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in 5 s"
        time.sleep(0.01)


def test_delete_from_one_adapter_keeps_the_other_placement(tmp_path: Path) -> None:
    directory = KeyDirectory()
    bus = init_event_bus(EventBusConfig(enabled=True))
    bus.register_subscriber(
        CacheEventSubscriber(
            sink=_DirectorySink(directory),
            instance_id="node-a",
            incarnation=1,
            flush_interval=0.0,
        )
    )
    bus.start()
    argv = ["--eviction-policy", "noop", "--l1-size-gb", "0.001", "--no-l1-use-lazy"]
    for name in ("disk-a", "disk-b"):
        spec = {"type": "fs", "base_path": str(tmp_path / name), "backend_name": name}
        argv += ["--l2-adapter", json.dumps(spec)]
    key = ObjectKey(ObjectKey.IntHash2Bytes(1), "m", 0)

    def l2_backends() -> list[str]:
        (placements,) = directory.lookup([key])
        return [p.backend for p in placements if p.tier is Tier.L2]

    try:
        storage = StorageManager(parse_args(argv))
        try:
            layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
            objects = storage.reserve_write([key], layout)
            storage.finish_write(list(objects), l1_owners_of(objects))
            _wait_until(lambda: l2_backends() == ["disk-a", "disk-b"])

            (adapter,) = [
                adapter
                for descriptor, adapter in storage.l2_adapters()
                if descriptor.backend_name == "disk-a"
            ]
            adapter.delete([key])
            _wait_until(lambda: "disk-a" not in l2_backends())
            assert l2_backends() == ["disk-b"]
        finally:
            storage.close()
    finally:
        bus.stop()
        init_event_bus(EventBusConfig(enabled=False))
