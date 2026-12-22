# SPDX-License-Identifier: Apache-2.0

# Standard
import asyncio

# Third Party
import httpx
import pytest

# First Party
from examples.disagg_prefill_mp import disagg_proxy_server as proxy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("world_size", "notifications"),
    [
        pytest.param(1, ((0, 1),), id="single-rank"),
        pytest.param(2, ((1, 0), (1, 0), (0, 1)), id="all-ranks-with-duplicate"),
    ],
)
async def test_proxy_waits_for_all_prefill_ranks(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    notifications: tuple[tuple[int, int], ...],
) -> None:
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(proxy, "main_event_loop", loop)
    prefill_request_id: asyncio.Future[str] = loop.create_future()
    decode_calls: list[httpx.Request] = []

    def prefill(request: httpx.Request) -> httpx.Response:
        prefill_request_id.set_result(request.headers["X-Request-Id"])
        return httpx.Response(200, json={})

    def decode(request: httpx.Request) -> httpx.Response:
        decode_calls.append(request)
        return httpx.Response(200, json={"choices": []})

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(prefill), base_url="http://prefill"
        ) as prefiller,
        httpx.AsyncClient(
            transport=httpx.MockTransport(decode), base_url="http://decode"
        ) as decoder,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy"
        ) as client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.telemetry_app),
            base_url="http://telemetry",
        ) as telemetry,
    ):
        monkeypatch.setattr(
            proxy.app.state, "prefill_clients", [proxy.ClientInfo(prefiller)]
        )
        monkeypatch.setattr(
            proxy.app.state, "decode_clients", [proxy.ClientInfo(decoder)]
        )
        task = asyncio.create_task(
            client.post("/v1/completions", json={"prompt": "A prompt"})
        )
        try:
            request_id = await asyncio.wait_for(prefill_request_id, timeout=1.0)
            for rank, notified in notifications:
                response = await telemetry.post(
                    "/api/v1/telemetry",
                    json={
                        "event": "request_store_finished",
                        "request_ids_set": [f"chatcmpl-{request_id}-suffix"],
                        "world_size": world_size,
                        "kv_rank": rank,
                    },
                )
                assert response.json()["notified"] == notified
                if not notified:
                    assert not task.done()
                    assert not decode_calls
            assert (await asyncio.wait_for(task, timeout=1.0)).status_code == 200
            assert len(decode_calls) == 1
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
