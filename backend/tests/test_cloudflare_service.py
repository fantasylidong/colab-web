from __future__ import annotations

import base64
import json
from typing import Any, Dict, List

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import TunnelRecord
from app.schemas import CloudflareConfigUpdateRequest
from app.services.cloudflare_service import CloudflareService


@pytest.mark.asyncio
async def test_cloudflare_service_api_v4_lifecycle(
    db_session: AsyncSession,
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> None:
    recorded: List[Dict[str, Any]] = []
    fake_tunnel_id = "11111111-2222-3333-4444-555555555555"
    fake_dns_id = "dns-rec-abcdef012345"
    fake_tunnel_token = "eyJhIjoiYWNjLXRlc3QiLCJ0IjoiMTExMSIsInMiOiJzZWNyZXQifQ=="
    cf_token = "cf_secret_api_token_1234567890"
    cf_account_id = "acc-00112233"
    cf_zone_id = "zone-44556677"

    def handler(request: httpx.Request) -> httpx.Response:
        body_text = request.content.decode("utf-8") if request.content else ""
        try:
            body_json = json.loads(body_text) if body_text else None
        except json.JSONDecodeError:
            body_json = body_text
        recorded.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": str(request.url.query, "utf-8") if isinstance(request.url.query, bytes) else str(request.url.query),
                "headers": dict(request.headers),
                "json": body_json,
            }
        )

        # Verify Authorization header on every Cloudflare API v4 call
        assert request.headers.get("authorization") == f"Bearer {cf_token}"

        path = request.url.path
        method = request.method

        if method == "GET" and path.endswith("/client/v4/user/tokens/verify"):
            return httpx.Response(200, json={"success": True, "result": {"id": "tok-1", "status": "active"}})
        if method == "GET" and path.endswith(f"/client/v4/zones/{cf_zone_id}"):
            return httpx.Response(200, json={"success": True, "result": {"id": cf_zone_id, "name": "example.com"}})
        if method == "GET" and path.endswith(f"/client/v4/accounts/{cf_account_id}/cfd_tunnel"):
            return httpx.Response(200, json={"success": True, "result": [{"id": "preexisting-tunnel"}]})
        if method == "POST" and path.endswith(f"/client/v4/accounts/{cf_account_id}/cfd_tunnel"):
            return httpx.Response(
                200,
                json={"success": True, "result": {"id": fake_tunnel_id, "name": body_json.get("name", "")}},
            )
        if method == "GET" and path.endswith(
            f"/client/v4/accounts/{cf_account_id}/cfd_tunnel/{fake_tunnel_id}/token"
        ):
            return httpx.Response(200, json={"success": True, "result": fake_tunnel_token})
        if method == "PUT" and path.endswith(
            f"/client/v4/accounts/{cf_account_id}/cfd_tunnel/{fake_tunnel_id}/configurations"
        ):
            return httpx.Response(200, json={"success": True, "result": {"config": body_json.get("config", {})}})
        if method == "GET" and path.endswith(f"/client/v4/zones/{cf_zone_id}/dns_records"):
            return httpx.Response(200, json={"success": True, "result": []})
        if method == "POST" and path.endswith(f"/client/v4/zones/{cf_zone_id}/dns_records"):
            return httpx.Response(
                200,
                json={"success": True, "result": {"id": fake_dns_id, "name": body_json.get("name", "")}},
            )
        if method == "DELETE" and path.endswith(f"/client/v4/zones/{cf_zone_id}/dns_records/{fake_dns_id}"):
            return httpx.Response(200, json={"success": True, "result": {"id": fake_dns_id}})
        if method == "DELETE" and path.endswith(
            f"/client/v4/accounts/{cf_account_id}/cfd_tunnel/{fake_tunnel_id}"
        ):
            return httpx.Response(200, json={"success": True, "result": {"id": fake_tunnel_id}})

        return httpx.Response(404, json={"success": False, "errors": [{"message": f"Unexpected {method} {path}"}]})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = CloudflareService(http_client=mock_client)

    try:
        # 0. When CF is disabled by default, provisioning returns {} gracefully with zero HTTP calls
        disabled_result = await service.provision_runtime_ingress(
            db=db_session,
            runtime_id="rt-disabled",
            subdomain="demo",
            service_url="http://127.0.0.1:8000",
            mode="direct_tunnel",
        )
        assert disabled_result == {}
        assert recorded == []

        # 1. Configure Cloudflare credentials (also verify secret masking via REST endpoint)
        await service.update_config(
            db_session,
            CloudflareConfigUpdateRequest(
                enabled=True,
                api_token=cf_token,
                account_id=cf_account_id,
                zone_id=cf_zone_id,
                base_domain="gpu.example.com",
                default_mode="direct_tunnel",
                control_plane_subdomain="colab",
            ),
        )

        cfg_resp = await client.get("/api/cloudflare/config", headers=admin_headers)
        assert cfg_resp.status_code == 200
        cfg_data = cfg_resp.json()
        assert cfg_data["enabled"] is True
        assert cfg_data["has_api_token"] is True
        assert cf_token not in cfg_resp.text
        assert cfg_data["base_domain"] == "gpu.example.com"

        # 2. Verify token, zone, and tunnel list endpoints
        test_res = await service.test_connection(db_session)
        assert test_res.ok is True
        assert test_res.token_status == "active"
        assert test_res.zone_name == "example.com"
        assert test_res.tunnel_count == 1
        assert any(r["method"] == "GET" and r["path"].endswith("/user/tokens/verify") for r in recorded)

        # 3. Provision runtime ingress: Tunnel -> Token -> Ingress Config -> DNS CNAME
        recorded.clear()
        provisioned = await service.provision_runtime_ingress(
            db=db_session,
            runtime_id="rt-vllm-001",
            subdomain="coder-h100",
            service_url="http://127.0.0.1:8000",
            mode="direct_tunnel",
        )

        assert provisioned["hostname"] == "coder-h100.gpu.example.com"
        assert provisioned["public_url"] == "https://coder-h100.gpu.example.com"
        assert provisioned["tunnel_id"] == fake_tunnel_id
        assert provisioned["tunnel_token"] == fake_tunnel_token
        assert provisioned["dns_record_id"] == fake_dns_id

        # Inspect exact HTTP calls made during provisioning
        post_tunnel = next(
            r for r in recorded if r["method"] == "POST" and r["path"].endswith(f"/accounts/{cf_account_id}/cfd_tunnel")
        )
        assert post_tunnel["json"]["config_src"] == "cloudflare"
        raw_secret = base64.b64decode(post_tunnel["json"]["tunnel_secret"])
        assert len(raw_secret) == 32

        get_token = next(
            r
            for r in recorded
            if r["method"] == "GET"
            and r["path"].endswith(f"/accounts/{cf_account_id}/cfd_tunnel/{fake_tunnel_id}/token")
        )
        assert get_token is not None

        put_cfg = next(
            r
            for r in recorded
            if r["method"] == "PUT"
            and r["path"].endswith(f"/accounts/{cf_account_id}/cfd_tunnel/{fake_tunnel_id}/configurations")
        )
        ingress = put_cfg["json"]["config"]["ingress"]
        assert ingress[0]["hostname"] == "coder-h100.gpu.example.com"
        assert ingress[0]["service"] == "http://127.0.0.1:8000"
        assert ingress[-1]["service"] == "http_status:404"

        post_dns = next(
            r for r in recorded if r["method"] == "POST" and r["path"].endswith(f"/zones/{cf_zone_id}/dns_records")
        )
        assert post_dns["json"]["type"] == "CNAME"
        assert post_dns["json"]["name"] == "coder-h100.gpu.example.com"
        assert post_dns["json"]["content"] == f"{fake_tunnel_id}.cfargotunnel.com"
        assert post_dns["json"]["proxied"] is True

        # TunnelRecord persisted in DB
        rec_rows = (await db_session.execute(select(TunnelRecord))).scalars().all()
        assert len(rec_rows) == 1
        assert rec_rows[0].tunnel_id == fake_tunnel_id
        assert rec_rows[0].dns_record_id == fake_dns_id

        # 4. Cleanup runtime ingress -> DELETE DNS record & DELETE Tunnel
        recorded.clear()
        await service.cleanup_runtime_ingress(db_session, "rt-vllm-001")

        assert any(
            r["method"] == "DELETE" and r["path"].endswith(f"/zones/{cf_zone_id}/dns_records/{fake_dns_id}")
            for r in recorded
        )
        assert any(
            r["method"] == "DELETE"
            and r["path"].endswith(f"/accounts/{cf_account_id}/cfd_tunnel/{fake_tunnel_id}")
            for r in recorded
        )
    finally:
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_cloudflare_router_endpoints_and_dns_upsert_put(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> None:
    from app.services.cloudflare_service import cloudflare_service

    recorded: List[Dict[str, Any]] = []
    cf_token = "cf_router_test_token_abcdef"
    cf_account_id = "acc-router-1"
    cf_zone_id = "zone-router-1"
    tunnel_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    existing_dns_id = "dns-existing-999"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append({"method": request.method, "path": request.url.path, "json": body})
        path = request.url.path
        method = request.method
        if method == "GET" and path.endswith("/user/tokens/verify"):
            return httpx.Response(200, json={"success": True, "result": {"status": "active"}})
        if method == "GET" and path.endswith(f"/zones/{cf_zone_id}"):
            return httpx.Response(200, json={"success": True, "result": {"id": cf_zone_id, "name": "demo.dev"}})
        if method == "GET" and path.endswith(f"/accounts/{cf_account_id}/cfd_tunnel"):
            return httpx.Response(200, json={"success": True, "result": []})
        if method == "POST" and path.endswith(f"/accounts/{cf_account_id}/cfd_tunnel"):
            return httpx.Response(200, json={"success": True, "result": {"id": tunnel_id}})
        if method == "GET" and path.endswith(f"/cfd_tunnel/{tunnel_id}/token"):
            return httpx.Response(200, json={"success": True, "result": "tok-router-xyz"})
        if method == "PUT" and path.endswith(f"/cfd_tunnel/{tunnel_id}/configurations"):
            return httpx.Response(200, json={"success": True, "result": {}})
        if method == "GET" and path.endswith(f"/zones/{cf_zone_id}/dns_records"):
            # Simulate an already-existing CNAME so CloudflareService uses PUT to update it
            return httpx.Response(
                200,
                json={"success": True, "result": [{"id": existing_dns_id, "name": "comfy.demo.dev"}]},
            )
        if method == "PUT" and path.endswith(f"/zones/{cf_zone_id}/dns_records/{existing_dns_id}"):
            return httpx.Response(200, json={"success": True, "result": {"id": existing_dns_id}})
        if method == "DELETE":
            return httpx.Response(200, json={"success": True, "result": {}})
        return httpx.Response(404, json={"success": False})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cloudflare_service.set_http_client(mock_client)
    try:
        put_cfg = await client.put(
            "/api/cloudflare/config",
            headers=admin_headers,
            json={
                "enabled": True,
                "api_token": cf_token,
                "account_id": cf_account_id,
                "zone_id": cf_zone_id,
                "base_domain": "demo.dev",
                "default_mode": "direct_tunnel",
            },
        )
        assert put_cfg.status_code == 200, put_cfg.text
        assert put_cfg.json()["has_api_token"] is True
        assert cf_token not in put_cfg.text

        test_resp = await client.post("/api/cloudflare/test", headers=admin_headers)
        assert test_resp.status_code == 200
        assert test_resp.json()["ok"] is True
        assert test_resp.json()["zone_name"] == "demo.dev"

        create_tun = await client.post(
            "/api/cloudflare/tunnels",
            headers=admin_headers,
            json={"subdomain": "comfy", "service_url": "http://127.0.0.1:8188", "mode": "direct_tunnel"},
        )
        assert create_tun.status_code == 200, create_tun.text
        tun_data = create_tun.json()
        assert tun_data["hostname"] == "comfy.demo.dev"
        assert tun_data["dns_record_id"] == existing_dns_id
        assert tun_data["tunnel_token"] == "tok-router-xyz"

        # Confirm DNS CNAME was updated via PUT rather than duplicated via POST
        put_dns = next(
            r for r in recorded if r["method"] == "PUT" and r["path"].endswith(f"/dns_records/{existing_dns_id}")
        )
        assert put_dns["json"]["content"] == f"{tunnel_id}.cfargotunnel.com"

        list_tuns = await client.get("/api/cloudflare/tunnels", headers=admin_headers)
        assert list_tuns.status_code == 200
        assert len(list_tuns.json()) == 1

        del_tun = await client.delete(f"/api/cloudflare/tunnels/{tun_data['id']}", headers=admin_headers)
        assert del_tun.status_code == 200
        list_after = await client.get("/api/cloudflare/tunnels", headers=admin_headers)
        assert list_after.json() == []
    finally:
        cloudflare_service.set_http_client(None)
        await mock_client.aclose()

