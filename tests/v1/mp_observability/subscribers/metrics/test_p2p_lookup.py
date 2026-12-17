# SPDX-License-Identifier: Apache-2.0

"""Tests for P2PLookupMetricsSubscriber.

``P2P_LOOKUP_FINISHED`` events increment ``lmcache_mp.p2p_lookups`` by
``outcome`` and record ``lmcache_mp.p2p_lookup_latency`` for every lookup
that was sent.
"""

# Standard
import time

# Third Party
import pytest

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.mp_observability.subscribers.metrics.p2p_lookup import (
    P2PLookupMetricsSubscriber,
)
from tests.v1.mp_observability.subscribers.metrics.counter_helpers import (
    counter_delta,
    counter_value,
    read_tagged_counters,
)
from tests.v1.mp_observability.subscribers.metrics.otel_setup import (
    histogram_count,
)

# Time for the drain thread to process queued events.
_DRAIN_WAIT = 0.15
_LATENCY = "lmcache_mp.p2p_lookup_latency"


@pytest.fixture
def bus():
    bus = EventBus(EventBusConfig(enabled=True, max_queue_size=100))
    bus.register_subscriber(P2PLookupMetricsSubscriber())
    return bus


def _publish(bus: EventBus, outcome: str, elapsed_s: float) -> None:
    bus.publish(
        Event(
            event_type=EventType.P2P_LOOKUP_FINISHED,
            metadata={"outcome": outcome, "elapsed_s": elapsed_s},
        )
    )


def test_subscribes_to_lookup_finished_only():
    subs = P2PLookupMetricsSubscriber().get_subscriptions()
    assert list(subs) == [EventType.P2P_LOOKUP_FINISHED]


def test_counts_by_outcome_and_times_sent_lookups(bus):
    counters_before = read_tagged_counters()
    latency_before = histogram_count(_LATENCY)

    bus.start()
    _publish(bus, "answered", 0.01)
    _publish(bus, "answered", 0.02)
    _publish(bus, "timeout", 3.0)
    _publish(bus, "failed", 0.5)
    _publish(bus, "skipped_unhealthy", 0.0)
    time.sleep(_DRAIN_WAIT)
    bus.stop()

    delta = counter_delta(counters_before, read_tagged_counters())
    assert counter_value(delta, "lmcache_mp.p2p_lookups", outcome="answered") == 2
    assert counter_value(delta, "lmcache_mp.p2p_lookups", outcome="timeout") == 1
    assert counter_value(delta, "lmcache_mp.p2p_lookups", outcome="failed") == 1
    assert (
        counter_value(delta, "lmcache_mp.p2p_lookups", outcome="skipped_unhealthy") == 1
    )
    # The skipped lookup was never sent, so it has no latency.
    assert histogram_count(_LATENCY) - latency_before == 4
