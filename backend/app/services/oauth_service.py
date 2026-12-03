from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from ..config import get_settings
from ..models import ColabAccount
from ..schemas import OAuthStartRequest, OAuthStartResponse
from ..security import decrypt_secret

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
DEFAULT_FLOW_TTL_SECONDS = 900


@dataclass
class _PendingOAuthFlow:
    flow_id: str
    name: str
    tier: str
    monthly_cu_budget: float
    notes: str
    client_id: str
    client_secret: str
    redirect_uri: str
    state: str
    expires_at: float
    code_verifier: str = ""


def _decode_jwt_payload_unverified(id_token: str) -> Dict[str, Any]:
    parts = id_token.split(".")
    if len(parts) < 2:
        return {}
    payload_b64 = parts[1]
    padding = "=" * (-len(payload_b64) % 4)
    try:
        raw = base64.urlsafe_b64decode((payload_b64 + padding).encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_auth_code(raw_input: str) -> str:
    cleaned = raw_input.strip()
    if cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        qs = parse_qs(parsed.query)
        if "code" in qs and qs["code"]:
            return qs["code"][0].strip()
    return cleaned


def _slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "colab-account"


class OAuthService:
    """Handles Google OAuth remote-code login, ADC import, credential verification, and ephemeral ADC files."""

    def __init__(
        self,
        http_client: Optional[httpx.AsyncClient] = None,
        flow_ttl_seconds: int = DEFAULT_FLOW_TTL_SECONDS,
    ) -> None:
        self._http_client = http_client
        self._flow_ttl_seconds = flow_ttl_seconds
        self._pending_flows: Dict[str, _PendingOAuthFlow] = {}

    @asynccontextmanager
    async def _client(self) -> AsyncIterator[httpx.AsyncClient]:
        if self._http_client is not None:
            yield self._http_client
            return
        async with httpx.AsyncClient(timeout=20.0) as client:
            yield client

    def _prune_expired(self) -> None:
        now = time.monotonic()
        expired = [fid for fid, flow in self._pending_flows.items() if flow.expires_at <= now]
        for fid in expired:
            self._pending_flows.pop(fid, None)

    def start_flow(self, req: OAuthStartRequest) -> OAuthStartResponse:
        self._prune_expired()
        settings = get_settings()

        client_id = (req.custom_client_id or "").strip() or settings.google_oauth_client_id
        client_secret = (req.custom_client_secret or "").strip() or settings.google_oauth_client_secret
        redirect_uri = settings.google_oauth_redirect_uri
        flow_id = secrets.token_urlsafe(16)
        state = secrets.token_urlsafe(24)
        # PKCE (RFC 7636). Google rejects this client + copy-paste redirect with
        # `redirect_uri_mismatch` unless the request carries a code challenge.
        code_verifier = secrets.token_urlsafe(64)
        code_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )

        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(settings.oauth_scopes_list),
            "state": state,
            "access_type": "offline",
            "prompt": "consent",
            "token_usage": "remote",
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"{GOOGLE_AUTH_URL}?{urlencode(params)}"

        self._pending_flows[flow_id] = _PendingOAuthFlow(
            flow_id=flow_id,
            name=req.name.strip(),
            tier=req.tier.strip() or "pro_plus",
            monthly_cu_budget=req.monthly_cu_budget,
            notes=req.notes,
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            state=state,
            expires_at=time.monotonic() + self._flow_ttl_seconds,
            code_verifier=code_verifier,
        )

        if settings.colab_provider == "mock":
            instructions = (
                "当前为 MOCK 模拟模式：可直接填入任意授权码（如 mock-auth-code）完成模拟绑定；"
                "切换到 REAL 模式后，请在无痕窗口打开上方 Google 授权链接并粘贴返回的授权码。"
            )
        else:
            instructions = (
                "1. 在新标签页或无痕窗口打开上方授权链接，登录目标 Google Colab 账户；\n"
                "2. 点击允许授权，复制页面显示的 Authorization Code；\n"
                "3. 将授权码粘贴到下方输入框提交即可完成隔离绑定。"
            )

        return OAuthStartResponse(
            flow_id=flow_id,
            auth_url=auth_url,
            redirect_uri=redirect_uri,
            instructions=instructions,
        )

    async def complete_flow(self, flow_id: str, code: str) -> Dict[str, Any]:
        self._prune_expired()
        flow = self._pending_flows.get(flow_id)
        if flow is None:
            raise ValueError("OAuth flow not found or expired; please restart login flow")

        cleaned_code = _extract_auth_code(code)
        if not cleaned_code:
            raise ValueError("Authorization code cannot be empty")

        settings = get_settings()
        if settings.colab_provider == "mock":
            slug = _slugify_name(flow.name)
            email = f"{slug}@mock.colab.local"
            digest = hashlib.sha256(f"{flow.name}:{cleaned_code}".encode("utf-8")).hexdigest()[:20]
            credentials_dict: Dict[str, Any] = {
                "type": "authorized_user",
                "client_id": flow.client_id,
                "client_secret": flow.client_secret,
                "refresh_token": f"1//mock-refresh-{digest}",
                "universe_domain": "googleapis.com",
                "account": email,
            }
            self._pending_flows.pop(flow_id, None)
            return {
                "name": flow.name,
                "email": email,
                "tier": flow.tier,
                "monthly_cu_budget": flow.monthly_cu_budget,
                "notes": flow.notes,
                "auth_mode": "oauth2",
                "credentials_dict": credentials_dict,
            }

        token_payload = {
            "code": cleaned_code,
            "client_id": flow.client_id,
            "client_secret": flow.client_secret,
            "redirect_uri": flow.redirect_uri,
            "grant_type": "authorization_code",
        }
        if flow.code_verifier:
            token_payload["code_verifier"] = flow.code_verifier
        async with self._client() as client:
            resp = await client.post(GOOGLE_TOKEN_URL, data=token_payload)
            try:
                token_data = resp.json()
            except Exception as exc:
                raise ValueError(f"Google OAuth token exchange returned non-JSON ({resp.status_code})") from exc

            if resp.status_code >= 400 or "error" in token_data:
                err_msg = token_data.get("error_description") or token_data.get("error") or resp.text
                raise ValueError(f"Google OAuth token exchange failed: {err_msg}")

            refresh_token = token_data.get("refresh_token", "")
            if not refresh_token:
                raise ValueError(
                    "Google did not return a refresh_token; please retry with prompt=consent or revoke prior app access"
                )

            access_token = token_data.get("access_token", "")
            email = ""
            if access_token:
                try:
                    info_resp = await client.get(
                        GOOGLE_USERINFO_URL,
                        headers={"Authorization": f"Bearer {access_token}"},
                    )
                    if info_resp.status_code == 200:
                        info_json = info_resp.json()
                        if isinstance(info_json, dict):
                            email = str(info_json.get("email") or "").strip()
                except Exception:
                    email = ""

            if not email and token_data.get("id_token"):
                claims = _decode_jwt_payload_unverified(str(token_data["id_token"]))
                email = str(claims.get("email") or "").strip()

        credentials_dict = {
            "type": "authorized_user",
            "client_id": flow.client_id,
            "client_secret": flow.client_secret,
            "refresh_token": refresh_token,
            "universe_domain": "googleapis.com",
        }
        if email:
            credentials_dict["account"] = email

        self._pending_flows.pop(flow_id, None)
        return {
            "name": flow.name,
            "email": email,
            "tier": flow.tier,
            "monthly_cu_budget": flow.monthly_cu_budget,
            "notes": flow.notes,
            "auth_mode": "oauth2",
            "credentials_dict": credentials_dict,
        }

    def parse_and_validate_adc(self, adc_json: str) -> Dict[str, Any]:
        try:
            data = json.loads(adc_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid ADC JSON: {exc.msg}") from exc

        if not isinstance(data, dict):
            raise ValueError("ADC payload must be a JSON object")

        cred_type = str(data.get("type") or "").strip()
        if cred_type == "service_account":
            missing = [k for k in ("client_email", "private_key") if not str(data.get(k) or "").strip()]
            if missing:
                raise ValueError(f"Service account JSON missing required fields: {', '.join(missing)}")
            return dict(data)

        missing = [
            k for k in ("refresh_token", "client_id", "client_secret") if not str(data.get(k) or "").strip()
        ]
        if missing:
            raise ValueError(f"Authorized user ADC JSON missing required fields: {', '.join(missing)}")

        normalized = dict(data)
        normalized["type"] = "authorized_user"
        return normalized

    def materialize_adc_file(self, account: ColabAccount, target_dir: Path) -> Path:
        if not account.encrypted_credentials:
            raise ValueError(f"Account '{account.name}' has no stored credentials")

        plaintext = decrypt_secret(account.encrypted_credentials)
        creds = self.parse_and_validate_adc(plaintext)

        target_dir.mkdir(parents=True, exist_ok=True)
        adc_path = target_dir / "adc.json"
        adc_path.write_text(json.dumps(creds, indent=2), encoding="utf-8")
        try:
            os.chmod(adc_path, 0o600)
        except OSError:
            pass
        return adc_path

    async def verify_account_credentials(self, account: ColabAccount) -> Tuple[bool, str]:
        if not account.encrypted_credentials:
            return False, "No stored credentials"

        try:
            plaintext = decrypt_secret(account.encrypted_credentials)
            creds = self.parse_and_validate_adc(plaintext)
        except Exception as exc:
            return False, str(exc)

        settings = get_settings()
        if settings.colab_provider == "mock":
            email = account.email or str(creds.get("account") or "") or f"{_slugify_name(account.name)}@mock.colab"
            return True, email

        if creds.get("type") == "service_account":
            email = str(creds.get("client_email") or account.email or "")
            return True, email

        refresh_payload = {
            "client_id": creds["client_id"],
            "client_secret": creds["client_secret"],
            "refresh_token": creds["refresh_token"],
            "grant_type": "refresh_token",
        }
        try:
            async with self._client() as client:
                resp = await client.post(GOOGLE_TOKEN_URL, data=refresh_payload)
                data = resp.json() if resp.content else {}
                if resp.status_code >= 400 or "access_token" not in data:
                    err = data.get("error_description") or data.get("error") or f"HTTP {resp.status_code}"
                    return False, f"Token refresh failed: {err}"

                email = account.email or str(creds.get("account") or "")
                access_token = data.get("access_token", "")
                if access_token:
                    try:
                        info_resp = await client.get(
                            GOOGLE_USERINFO_URL,
                            headers={"Authorization": f"Bearer {access_token}"},
                        )
                        if info_resp.status_code == 200:
                            info = info_resp.json()
                            if isinstance(info, dict) and info.get("email"):
                                email = str(info["email"]).strip()
                    except Exception:
                        pass
                return True, email
        except Exception as exc:
            return False, f"Credential verification error: {exc}"


oauth_service = OAuthService()
