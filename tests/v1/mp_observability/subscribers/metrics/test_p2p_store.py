# SPDX-License-Identifier: Apache-2.0

"""Tests for P2PStoreMetricsSubscriber."""

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.mp_observability.subscribers.metrics.p2p_store import (
    P2PStoreMetricsSubscriber,
)
from tests.v1.mp_observability.subscribers.metrics.counter_helpers import (
    counter_delta,
    counter_value,
    make_key,
    read_tagged_counters,
)


def test_unmatched_names_are_counted_per_model():
    before = read_tagged_counters()
    bus = EventBus(EventBusConfig(enabled=True, max_queue_size=100))
    bus.register_subscriber(P2PStoreMetricsSubscriber())
    bus.start()
    keys = [make_key("llama-7b", i) for i in range(3)] + [make_key("qwen", 0)]
    bus.publish(
        Event(event_type=EventType.P2P_STORE_TO_UNMATCHED, metadata={"keys": keys})
    )
    bus.stop()

    delta = counter_delta(before, read_tagged_counters())
    name = "lmcache_mp.p2p_store_to_unmatched"
    assert counter_value(delta, name, model_name="llama-7b") == 3
    assert counter_value(delta, name, model_name="qwen") == 1
