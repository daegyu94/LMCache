# SPDX-License-Identifier: Apache-2.0

"""P2P store metrics subscriber — OTel counter for unmatched peer names.

- ``lmcache_mp.p2p_store_to_unmatched`` — count of keys whose request named a
  peer in ``lmcache.p2p.store_to`` that matches no known peer, so they were not
  sent. Tagged by ``model_name``.
"""

# Future
from __future__ import annotations

# Standard
from collections import Counter

# Third Party
from opentelemetry import metrics

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber


class P2PStoreMetricsSubscriber(EventSubscriber):
    """Maintains the OTel counter for keys that named an unknown peer."""

    def __init__(self) -> None:
        meter = metrics.get_meter("lmcache_mp.health")
        self._unmatched_counter = meter.create_counter(
            "lmcache_mp.p2p_store_to_unmatched",
            description=(
                "Count of keys not sent to the peer their request named in "
                "``lmcache.p2p.store_to`` because the name matches no known "
                "peer. Tagged by ``model_name``."
            ),
            unit="chunks",
        )

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {EventType.P2P_STORE_TO_UNMATCHED: self._on_store_to_unmatched}

    def _on_store_to_unmatched(self, event: Event) -> None:
        keys: list[ObjectKey] = event.metadata["keys"]
        for model_name, count in Counter(k.model_name for k in keys).items():
            self._unmatched_counter.add(count, {"model_name": model_name})
