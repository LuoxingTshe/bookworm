"""Offline client/server checks with a simulated authorization server."""
import asyncio
import time
from pathlib import Path

import httpx
import pytest

pytest.importorskip("mcp")
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from bookworm import service
from bookworm.errors import BusyError, NoCitableLiteratureError
from bookworm.mcp_server import RemoteSettings, SCOPE, TokenVerifier, create_server


@pytest.fixture
def cfg():
    return RemoteSettings(url="https://books.example/mcp", issuer="https://issuer.example/realm",
                          introspection_url="https://issuer.example/introspect", client_id="bookworm",
                          client_secret="test-only", subject="owner")


def token_info(cfg):
    return {"active": True, "exp": int(time.time()) + 300, "aud": cfg.url, "sub": cfg.subject,
            "scope": SCOPE, "client_id": "desktop", "iss": cfg.issuer}


@pytest.mark.parametrize("override", [{"active": False}, {"exp": 1}, {"sub": "other"}, {"aud": ["elsewhere"]},
                                      {"iss": "other"}, {"scope": None}])
def test_reject_unusable_token(cfg, respx_mock, override):
    respx_mock.post(cfg.introspection_url).mock(return_value=httpx.Response(200, json=token_info(cfg) | override))
    assert asyncio.run(TokenVerifier(cfg).verify_token("fixture")) is None


def test_protocol(cfg, respx_mock, monkeypatch):
    info = token_info(cfg)
    respx_mock.post(cfg.introspection_url).mock(side_effect=lambda req: httpx.Response(200, json=info))
    saved = service.RunResult(command="search_claims", run_dir="/srv/runs/run-1", corpus="/srv/runs/run-1/corpus.json",
                              summary=service.CorpusSummary(), claims=[
                                  service.ClaimOutcome(id="C1", text="claim", stance="neutral", status="found",
                                      citable=[service.CitationBrief(id="W1", title="Example", evidence="Abstract")])])

    def retrieve(request, **kwargs):
        assert request.claims[0].stance == "neutral"
        return saved

    monkeypatch.setattr(service, "run", retrieve)
    app = create_server(cfg).streamable_http_app()

    async def check():
        async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app)) as client:
            challenge = await client.post(cfg.url)
            assert challenge.status_code == 401
            assert "resource_metadata" in challenge.headers["www-authenticate"]
            meta = await client.get("https://books.example/.well-known/oauth-protected-resource/mcp")
            assert meta.json()["resource"] == cfg.url
            client.headers["Authorization"] = "Bearer fixture"
            info["scope"] = "other"
            assert (await client.post(cfg.url)).status_code == 403
            info["scope"] = SCOPE
            async with streamable_http_client(cfg.url, http_client=client) as (rx, tx, _), ClientSession(rx, tx) as session:
                await session.initialize()
                assert [t.name for t in (await session.list_tools()).tools] == ["search_claims"]
                args = {"request": {"claims": ["claim"], "stance": "neutral"}}
                result = await session.call_tool("search_claims", args)
                assert not result.isError and result.structuredContent["complete"]
                assert result.structuredContent["claims"][0]["citable"][0]["evidence"] == "Abstract"
                assert result.structuredContent["artifacts"]["corpus"] == "corpus.json"
                forbidden = await session.call_tool("search_claims", {"request": {"claims": ["x"], "out": "/tmp/x"}})
                assert forbidden.isError
                saved.complete = False
                saved.warnings = ["partial"]
                partial = (await session.call_tool("search_claims", args)).structuredContent
                assert partial["ok"] and not partial["complete"] and partial["warnings"] == ["partial"]
                def no_citations(*args, **kwargs):
                    exc = NoCitableLiteratureError(["C1"], 5)
                    saved.error = {"code": exc.code, "message": str(exc)}
                    exc.result = saved
                    raise exc
                monkeypatch.setattr(service, "run", no_citations)
                failed = (await session.call_tool("search_claims", args)).structuredContent
                assert not failed["ok"] and "无法检索到可引用文献" in failed["error"]["message"]
                assert failed["run_id"] == "run-1"
                def busy(*args, **kwargs):
                    raise BusyError("Workspace busy")
                monkeypatch.setattr(service, "run", busy)
                blocked = (await session.call_tool("search_claims", args)).structuredContent
                assert blocked["error"]["code"] == "busy"

    asyncio.run(check())


def test_search_with_offline_providers(tmp_path, monkeypatch):
    pytest.importorskip("fcntl", reason="Bookworm retrieval uses POSIX workspace locks")
    from conftest import FakeLLM, FakeOA
    from bookworm.config import Settings
    from bookworm.requests import ResearchRequest

    settings = Settings(_env_file=None, deepseek_api_key="test-only", scib_corpora_dir=tmp_path / "runs",
                        scib_cache_dir=tmp_path / "cache")
    monkeypatch.setattr(service, "get_settings", lambda: settings)
    monkeypatch.setattr(service, "make_clients", lambda *args: (FakeLLM(), FakeOA(), None))
    request = ResearchRequest.model_validate({"claims": ["GNNs dock molecules"], "source": "openalex"})
    result = service.search_claims(request)
    assert result.complete and result.claims[0].citable[0].evidence
    run = settings.scib_corpora_dir / result.run_id
    for name in result.artifacts.values():
        assert Path(name).name == name and (run / name).is_file()
