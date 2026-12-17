# SPDX-License-Identifier: Apache-2.0

"""P2P lookup metrics subscriber.

Consumes ``P2P_LOOKUP_FINISHED``, published once per lookup to one peer when
the prefetch controller collects it, and emits:

- ``lmcache_mp.p2p_lookups`` — counter of peer lookups by ``outcome``:
    * ``answered``          — the peer returned its result (hit or miss).
    * ``timeout``           — the peer did not acknowledge the lookup within
      its RPC deadline, or returned no result before the lookup deadline;
      a miss.
    * ``failed``            — the RPC failed; a miss.
    * ``skipped_unhealthy`` — not sent, the peer is marked unresponsive; a miss.
- ``lmcache_mp.p2p_lookup_latency`` — histogram of seconds from sending a
  lookup to collecting it, for every lookup that was sent.

Lookups that are not ``answered`` cost the request its hits on that peer, and
a frozen peer shows up as ``timeout`` lookups that each wait the full
deadline. Peers come and go, so the metrics carry no per-peer label; each
adapter's ``is_healthy`` in ``/status`` names the peer.
"""

# Future
from __future__ import annotations

# Third Party
from opentelemetry import metrics

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber

# Answered lookups take milliseconds; the RPC deadline is 3 s and the default
# lookup deadline 10 s.
_LATENCY_BUCKETS_S = [
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    3.5,
    5.0,
    10.5,
]


class P2PLookupMetricsSubscriber(EventSubscriber):
    """Maintains OTel metrics for lookups sent to P2P peers."""

    def __init__(self) -> None:
        meter = metrics.get_meter("lmcache_mp.p2p")
        self._lookups = meter.create_counter(
            "lmcache_mp.p2p_lookups",
            description=(
                "Lookups to P2P peers, by ``outcome`` = answered | timeout | "
                "failed | skipped_unhealthy."
            ),
        )
        self._latency = meter.create_histogram(
            "lmcache_mp.p2p_lookup_latency",
            description=(
                "Seconds from sending a lookup to a P2P peer to collecting its "
                "result, timeout or failure."
            ),
            unit="s",
            explicit_bucket_boundaries_advisory=_LATENCY_BUCKETS_S,
        )

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {EventType.P2P_LOOKUP_FINISHED: self._on_lookup_finished}

    def _on_lookup_finished(self, event: Event) -> None:
        outcome: str = event.metadata["outcome"]
        self._lookups.add(1, {"outcome": outcome})
        if outcome != "skipped_unhealthy":
            self._latency.record(event.metadata["elapsed_s"])
