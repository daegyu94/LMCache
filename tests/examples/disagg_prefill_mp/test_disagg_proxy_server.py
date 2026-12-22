# SPDX-License-Identifier: Apache-2.0

# Standard
import asyncio

# Third Party
import httpx
import pytest

# First Party
from examples.disagg_prefill_mp import disagg_proxy_server as proxy


@pytest.mark.asyncio
@pytest.mark.parametrize("notify", [False, True], ids=["missing", "received"])
async def test_proxy_waits_for_store_notification(
    monkeypatch: pytest.MonkeyPatch, notify: bool
) -> None:
    monkeypatch.setattr(proxy, "main_event_loop", asyncio.get_running_loop())
    monkeypatch.setattr(proxy, "_STORE_NOTIFICATION_TIMEOUT_S", 0.05, raising=False)
    request_ids: list[str] = []
    decode_calls: list[httpx.Request] = []

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy.telemetry_app),
        base_url="http://telemetry",
    ) as telemetry:

        async def send_notification() -> httpx.Response:
            return await telemetry.post(
                "/api/v1/telemetry",
                json={
                    "event": "request_store_finished",
                    "request_ids_set": [f"chatcmpl-{request_ids[0]}-suffix"],
                },
            )

        async def prefill(request: httpx.Request) -> httpx.Response:
            request_ids.append(request.headers["X-Request-Id"])
            if notify:
                response = await send_notification()
                assert response.json()["notified"] == 1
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
        ):
            monkeypatch.setattr(
                proxy.app.state, "prefill_clients", [proxy.ClientInfo(prefiller)]
            )
            monkeypatch.setattr(
                proxy.app.state, "decode_clients", [proxy.ClientInfo(decoder)]
            )
            response = await asyncio.wait_for(
                client.post("/v1/completions", json={"prompt": "A prompt"}),
                timeout=1.0,
            )

        assert response.status_code == (200 if notify else 504)
        assert len(decode_calls) == int(notify)
        assert (await send_notification()).json()["notified"] == 0
