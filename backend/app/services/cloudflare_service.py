from __future__ import annotations

import base64
import logging
import re
import secrets
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional, Tuple

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import CloudflareConfig, TunnelRecord
from ..schemas import (
    CloudflareConfigResponse,
    CloudflareConfigUpdateRequest,
    CloudflareTestResponse,
)
from ..security import decrypt_secret, encrypt_secret, mask_secret

logger = logging.getLogger(__name__)

CF_API_BASE = "https://api.cloudflare.com/client/v4"


def _sanitize_subdomain(subdomain: str, base_domain: str) -> str:
    cleaned = subdomain.strip().lower().strip(".")
    base = base_domain.strip().lower().strip(".")
    if base and cleaned.endswith("." + base):
        cleaned = cleaned[: -(len(base) + 1)]
    labels = []
    for part in cleaned.split("."):
        lbl = re.sub(r"[^a-z0-9-]+", "-", part).strip("-")
        if lbl:
            labels.append(lbl[:63])
    return ".".join(labels)


def _cf_error_message(body: Any, status_code: int) -> str:
    if isinstance(body, dict):
        errors = body.get("errors")
        if isinstance(errors, list) and errors:
            parts = []
            for err in errors:
                if isinstance(err, dict):
                    code = err.get("code")
                    msg = err.get("message") or str(err)
                    parts.append(f"[{code}] {msg}" if code is not None else msg)
                else:
                    parts.append(str(err))
            return "; ".join(parts)
        if body.get("message"):
            return str(body["message"])
    return f"Cloudflare API error (HTTP {status_code})"


class CloudflareService:
    """Manages Cloudflare API v4 Named Tunnels, remote ingress rules, and DNS CNAME records."""

    def __init__(self, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self._http_client = http_client

    def set_http_client(self, http_client: Optional[httpx.AsyncClient]) -> None:
        self._http_client = http_client

    @asynccontextmanager
    async def _client(self) -> AsyncIterator[httpx.AsyncClient]:
        if self._http_client is not None:
            yield self._http_client
            return
        async with httpx.AsyncClient(timeout=30.0) as client:
            yield client

    def _headers(self, api_token: str) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }

    async def _cf_request(
        self,
        client: httpx.AsyncClient,
        method: str,
        path: str,
        api_token: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        allow_404: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        url = f"{CF_API_BASE}{path}"
        resp = await client.request(
            method,
            url,
            headers=self._headers(api_token),
            params=params,
            json=json_body,
        )
        try:
            body = resp.json() if resp.content else {}
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {"result": body}

        if resp.status_code == 404 and allow_404:
            return resp.status_code, body
        if resp.status_code >= 400 or body.get("success") is False:
            raise RuntimeError(_cf_error_message(body, resp.status_code))
        return resp.status_code, body

    def _decrypt_token(self, cfg: CloudflareConfig) -> str:
        if not cfg.encrypted_api_token:
            return ""
        try:
            return decrypt_secret(cfg.encrypted_api_token)
        except ValueError:
            return ""

    async def get_or_init_config(self, db: AsyncSession) -> CloudflareConfig:
        result = await db.execute(select(CloudflareConfig).where(CloudflareConfig.id == 1))
        cfg = result.scalar_one_or_none()
        if cfg is not None:
            return cfg

        settings = get_settings()
        raw_token = settings.cf_api_token.strip()
        account_id = settings.cf_account_id.strip()
        zone_id = settings.cf_zone_id.strip()
        base_domain = settings.cf_base_domain.strip().lower().lstrip(".")
        default_mode = settings.cf_default_mode.strip() or "direct_tunnel"
        if default_mode not in ("direct_tunnel", "control_plane_proxy"):
            default_mode = "direct_tunnel"

        cfg = CloudflareConfig(
            id=1,
            enabled=bool(raw_token and account_id and zone_id and base_domain),
            encrypted_api_token=encrypt_secret(raw_token) if raw_token else "",
            account_id=account_id,
            zone_id=zone_id,
            base_domain=base_domain,
            default_mode=default_mode,
            control_plane_subdomain="colab",
            control_plane_tunnel_id="",
        )
        db.add(cfg)
        await db.commit()
        await db.refresh(cfg)
        return cfg

    async def update_config(
        self,
        db: AsyncSession,
        req: CloudflareConfigUpdateRequest,
    ) -> CloudflareConfig:
        cfg = await self.get_or_init_config(db)
        cfg.enabled = req.enabled
        if req.api_token is not None and req.api_token.strip():
            cfg.encrypted_api_token = encrypt_secret(req.api_token.strip())
        cfg.account_id = req.account_id.strip()
        cfg.zone_id = req.zone_id.strip()
        cfg.base_domain = req.base_domain.strip().lower().lstrip(".")
        if req.default_mode in ("direct_tunnel", "control_plane_proxy"):
            cfg.default_mode = req.default_mode
        cfg.control_plane_subdomain = req.control_plane_subdomain.strip().lower().strip(".") or "colab"

        await db.commit()
        await db.refresh(cfg)
        return cfg

    def to_config_response(self, cfg: CloudflareConfig) -> CloudflareConfigResponse:
        token = self._decrypt_token(cfg)
        return CloudflareConfigResponse(
            enabled=cfg.enabled,
            has_api_token=bool(token),
            token_preview=mask_secret(token) if token else "",
            account_id=cfg.account_id,
            zone_id=cfg.zone_id,
            base_domain=cfg.base_domain,
            default_mode=cfg.default_mode,
            control_plane_subdomain=cfg.control_plane_subdomain,
            control_plane_tunnel_id=cfg.control_plane_tunnel_id,
            updated_at=cfg.updated_at,
        )

    async def test_connection(self, db: AsyncSession) -> CloudflareTestResponse:
        cfg = await self.get_or_init_config(db)
        api_token = self._decrypt_token(cfg)
        if not api_token:
            return CloudflareTestResponse(ok=False, message="Cloudflare API Token 未配置")

        token_status = ""
        zone_name = ""
        tunnel_count = 0

        try:
            async with self._client() as client:
                _, verify_body = await self._cf_request(
                    client,
                    "GET",
                    "/user/tokens/verify",
                    api_token,
                )
                verify_res = verify_body.get("result") or {}
                if isinstance(verify_res, dict):
                    token_status = str(verify_res.get("status") or "active")
                else:
                    token_status = "active"

                if cfg.zone_id:
                    _, zone_body = await self._cf_request(
                        client,
                        "GET",
                        f"/zones/{cfg.zone_id}",
                        api_token,
                    )
                    zone_res = zone_body.get("result") or {}
                    if isinstance(zone_res, dict):
                        zone_name = str(zone_res.get("name") or "")

                if cfg.account_id:
                    _, tunnel_body = await self._cf_request(
                        client,
                        "GET",
                        f"/accounts/{cfg.account_id}/cfd_tunnel",
                        api_token,
                        params={"is_deleted": "false"},
                    )
                    tunnels = tunnel_body.get("result")
                    if isinstance(tunnels, list):
                        tunnel_count = len(tunnels)

            return CloudflareTestResponse(
                ok=True,
                token_status=token_status,
                zone_name=zone_name,
                tunnel_count=tunnel_count,
                message="Cloudflare API 连接验证通过",
            )
        except Exception as exc:
            return CloudflareTestResponse(
                ok=False,
                token_status=token_status,
                zone_name=zone_name,
                tunnel_count=tunnel_count,
                message=str(exc),
            )

    async def provision_runtime_ingress(
        self,
        db: AsyncSession,
        runtime_id: Optional[str],
        subdomain: str,
        service_url: str,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = await self.get_or_init_config(db)
        api_token = self._decrypt_token(cfg)
        if (
            not cfg.enabled
            or not api_token
            or not cfg.account_id
            or not cfg.zone_id
            or not cfg.base_domain
            or not (subdomain or "").strip()
        ):
            return {}

        clean_sub = _sanitize_subdomain(subdomain, cfg.base_domain)
        if not clean_sub:
            raise ValueError(f"Invalid Cloudflare subdomain: {subdomain}")

        hostname = f"{clean_sub}.{cfg.base_domain}"
        resolved_mode = (mode or "").strip() or cfg.default_mode or "direct_tunnel"
        suffix = (runtime_id[:6] if runtime_id else secrets.token_hex(3)).lower()
        tunnel_name = re.sub(r"[^a-z0-9-]+", "-", f"colabweb-{clean_sub}-{suffix}").strip("-")[:63]
        tunnel_secret = base64.b64encode(secrets.token_bytes(32)).decode("ascii")

        async with self._client() as client:
            # 1. Create Named Tunnel
            _, create_body = await self._cf_request(
                client,
                "POST",
                f"/accounts/{cfg.account_id}/cfd_tunnel",
                api_token,
                json_body={
                    "name": tunnel_name,
                    "tunnel_secret": tunnel_secret,
                    "config_src": "cloudflare",
                },
            )
            tunnel_res = create_body.get("result") or {}
            tunnel_id = str(tunnel_res.get("id") or "")
            if not tunnel_id:
                raise RuntimeError("Cloudflare tunnel creation returned no tunnel id")

            # 2. Fetch Tunnel Token
            _, token_body = await self._cf_request(
                client,
                "GET",
                f"/accounts/{cfg.account_id}/cfd_tunnel/{tunnel_id}/token",
                api_token,
            )
            raw_tok = token_body.get("result")
            if isinstance(raw_tok, dict):
                tunnel_token = str(raw_tok.get("token") or "")
            else:
                tunnel_token = str(raw_tok or "")

            # 3. Configure Remote Ingress Rules
            await self._cf_request(
                client,
                "PUT",
                f"/accounts/{cfg.account_id}/cfd_tunnel/{tunnel_id}/configurations",
                api_token,
                json_body={
                    "config": {
                        "ingress": [
                            {
                                "hostname": hostname,
                                "service": service_url,
                            },
                            {
                                "service": "http_status:404",
                            },
                        ]
                    }
                },
            )

            # 4. Upsert DNS CNAME -> {tunnel_id}.cfargotunnel.com
            _, dns_list_body = await self._cf_request(
                client,
                "GET",
                f"/zones/{cfg.zone_id}/dns_records",
                api_token,
                params={"type": "CNAME", "name": hostname},
            )
            existing_records = dns_list_body.get("result")
            dns_payload = {
                "type": "CNAME",
                "name": hostname,
                "content": f"{tunnel_id}.cfargotunnel.com",
                "proxied": True,
                "ttl": 1,
            }

            if isinstance(existing_records, list) and existing_records:
                existing_id = str(existing_records[0].get("id") or "")
                _, dns_put_body = await self._cf_request(
                    client,
                    "PUT",
                    f"/zones/{cfg.zone_id}/dns_records/{existing_id}",
                    api_token,
                    json_body=dns_payload,
                )
                dns_res = dns_put_body.get("result") or {}
                dns_record_id = str(dns_res.get("id") or existing_id)
            else:
                _, dns_post_body = await self._cf_request(
                    client,
                    "POST",
                    f"/zones/{cfg.zone_id}/dns_records",
                    api_token,
                    json_body=dns_payload,
                )
                dns_res = dns_post_body.get("result") or {}
                dns_record_id = str(dns_res.get("id") or "")

        record = TunnelRecord(
            tunnel_id=tunnel_id,
            tunnel_name=tunnel_name,
            hostname=hostname,
            dns_record_id=dns_record_id,
            service_url=service_url,
            runtime_id=runtime_id,
            mode=resolved_mode,
            status="active",
        )
        db.add(record)
        await db.commit()
        await db.refresh(record)

        return {
            "record_id": record.id,
            "hostname": hostname,
            "public_url": f"https://{hostname}",
            "tunnel_id": tunnel_id,
            "tunnel_name": tunnel_name,
            "tunnel_token": tunnel_token,
            "dns_record_id": dns_record_id,
            "mode": resolved_mode,
        }

    async def _delete_remote_resources(
        self,
        cfg: CloudflareConfig,
        api_token: str,
        record: TunnelRecord,
    ) -> None:
        if not api_token:
            return
        async with self._client() as client:
            if record.dns_record_id and cfg.zone_id:
                try:
                    await self._cf_request(
                        client,
                        "DELETE",
                        f"/zones/{cfg.zone_id}/dns_records/{record.dns_record_id}",
                        api_token,
                        allow_404=True,
                    )
                except Exception as exc:
                    logger.warning("Failed to delete DNS record %s: %s", record.dns_record_id, exc)

            if record.tunnel_id and cfg.account_id:
                try:
                    await self._cf_request(
                        client,
                        "DELETE",
                        f"/accounts/{cfg.account_id}/cfd_tunnel/{record.tunnel_id}",
                        api_token,
                        allow_404=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "Direct delete failed for tunnel %s (%s); attempting connection cleanup",
                        record.tunnel_id,
                        exc,
                    )
                    try:
                        await self._cf_request(
                            client,
                            "DELETE",
                            f"/accounts/{cfg.account_id}/cfd_tunnel/{record.tunnel_id}/connections",
                            api_token,
                            allow_404=True,
                        )
                        await self._cf_request(
                            client,
                            "DELETE",
                            f"/accounts/{cfg.account_id}/cfd_tunnel/{record.tunnel_id}",
                            api_token,
                            allow_404=True,
                        )
                    except Exception as exc2:
                        logger.warning("Failed to delete tunnel %s after connection cleanup: %s", record.tunnel_id, exc2)

    async def cleanup_runtime_ingress(self, db: AsyncSession, runtime_id: str) -> None:
        result = await db.execute(
            select(TunnelRecord).where(TunnelRecord.runtime_id == runtime_id)
        )
        records = list(result.scalars().all())
        if not records:
            return

        cfg = await self.get_or_init_config(db)
        api_token = self._decrypt_token(cfg)
        for record in records:
            await self._delete_remote_resources(cfg, api_token, record)
            await db.delete(record)
        await db.commit()

    async def delete_tunnel_record(self, db: AsyncSession, record_id: str) -> None:
        result = await db.execute(
            select(TunnelRecord).where(
                (TunnelRecord.id == record_id) | (TunnelRecord.tunnel_id == record_id)
            )
        )
        record = result.scalar_one_or_none()
        if record is None:
            raise KeyError(f"Tunnel record not found: {record_id}")

        cfg = await self.get_or_init_config(db)
        api_token = self._decrypt_token(cfg)
        await self._delete_remote_resources(cfg, api_token, record)
        await db.delete(record)
        await db.commit()


cloudflare_service = CloudflareService()
