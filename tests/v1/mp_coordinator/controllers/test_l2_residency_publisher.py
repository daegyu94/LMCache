# SPDX-License-Identifier: Apache-2.0
"""L2ResidencyPublisher configuration without an engine package."""

# Standard
import asyncio

# Third Party
import pytest

# First Party
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.controllers import build_controllers
from lmcache.v1.mp_coordinator.controllers.l2_residency_publisher import (
    L2ResidencyPublisher,
)
from lmcache.v1.mp_coordinator.views import build_views

MODELS = [{"model": "m", "tags": {}}]
STREAM = {"model": "m", "pub": "ipc://pub", "snapshot": "ipc://snap"}


def _publisher(section: object, encoder=None) -> L2ResidencyPublisher:
    config = MPCoordinatorConfig(
        extra_config={"l2_residency": section}, l2_residency_encoder=encoder
    )
    return build_controllers(config, build_views(config)).get(L2ResidencyPublisher)


@pytest.mark.parametrize("section", [None, False, {"models": MODELS}])
def test_without_publishers_the_controller_is_inert(section) -> None:
    publisher = _publisher(section)

    async def enter_and_leave() -> None:
        async with publisher.run(runtime=None):  # type: ignore[arg-type]
            pass

    asyncio.run(enter_and_leave())


def test_publishers_need_an_encoder() -> None:
    section = {"models": MODELS, "block_size": 2, "publishers": {"pool:fs": STREAM}}
    with pytest.raises(ValueError, match="l2_residency_encoder"):
        _publisher(section)
