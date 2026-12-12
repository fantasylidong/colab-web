from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application runtime configuration loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Colab Web"
    app_env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # Storage & directories
    data_dir: Path = Field(default_factory=lambda: _default_repo_root() / "data")
    notebooks_dir: Path = Field(default_factory=lambda: _default_repo_root() / "notebooks")
    extra_notebooks_dirs: str = Field(
        default="",
        description="Comma-separated additional directories containing .ipynb notebooks",
    )
    manifests_path: Path = Field(
        default_factory=lambda: _default_repo_root() / "templates" / "manifests.yaml"
    )
    # Runnable ComfyUI workflows seeded into Studio as built-in presets (see studio_library).
    studio_workflows_dir: Path = Field(
        default_factory=lambda: _default_repo_root() / "templates" / "studio_workflows"
    )
    static_dir: Path = Field(default_factory=lambda: _default_repo_root() / "backend" / "static")
    database_url: Optional[str] = None

    # Security
    master_key: str = Field(
        default="",
        description="Secret key used to derive Fernet encryption key and JWT signing secret",
    )
    jwt_expire_hours: int = 168
    admin_username: str = ""
    admin_password: str = ""
    cors_origins: str = "*"

    # Colab CLI / Provider settings
    colab_provider: str = Field(
        default="real",
        description="Execution backend: 'real' (google-colab-cli) or 'mock' (local simulation/testing)",
    )
    colab_cli_bin: str = "colab"
    google_oauth_client_id: str = (
        "764086051850-6qr4p6gpi6hn506pt8ejuq83di341hur.apps.googleusercontent.com"
    )
    google_oauth_client_secret: str = "d-FL95Q19q7MQmFpd7hHD0Ty"
    google_oauth_redirect_uri: str = (
        "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
    )
    google_oauth_scopes: str = (
        "openid,"
        "https://www.googleapis.com/auth/cloud-platform,"
        "https://www.googleapis.com/auth/userinfo.email,"
        "https://www.googleapis.com/auth/colaboratory"
    )

    # Runtime defaults
    default_idle_timeout_minutes: int = 25
    watchdog_interval_seconds: int = 30
    runtime_boot_timeout_seconds: int = 900
    # Seconds `colab exec` may stay silent before it is aborted (0 = no limit). The CLI's own default
    # is 30 s, which package installs and model downloads routinely exceed.
    colab_exec_idle_timeout_seconds: int = 1800
    # How long one gateway request waits for a stopped machine to boot before answering 503 with
    # Retry-After (the machine keeps booting; clients simply ask again).
    gateway_wake_timeout_seconds: int = 540
    # Max seconds the gateway waits on a Colab upstream (long generations, big audio/video jobs).
    gateway_upstream_timeout_seconds: int = 600
    # Max seconds /gateway/v1/images/generations blocks waiting for a ComfyUI job before returning.
    gateway_image_wait_seconds: int = 300

    # Optional initial Cloudflare defaults (can also be configured in WebUI)
    cf_api_token: str = ""
    cf_account_id: str = ""
    cf_zone_id: str = ""
    cf_base_domain: str = ""
    cf_default_mode: str = "direct_tunnel"  # direct_tunnel | control_plane_proxy

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "accounts").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "tmp").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_file = (self.data_dir / "colab_web.db").resolve()
        return f"sqlite+aiosqlite:///{db_file.as_posix()}"

    @property
    def resolved_master_key(self) -> str:
        if self.master_key:
            return self.master_key
        key_file = self.data_dir / ".master_key"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if key_file.exists():
            return key_file.read_text(encoding="utf-8").strip()
        generated = secrets.token_urlsafe(48)
        key_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(key_file, 0o600)
        except OSError:
            pass
        return generated

    @property
    def notebook_search_dirs(self) -> List[Path]:
        dirs: List[Path] = [self.notebooks_dir, self.data_dir / "uploads"]
        if self.extra_notebooks_dirs.strip():
            for raw in self.extra_notebooks_dirs.split(","):
                cleaned = raw.strip()
                if cleaned:
                    dirs.append(Path(cleaned))
        # Also auto-include parent directory if sibling notebooks exist (e.g. ../ComfyUI_*.ipynb)
        parent = _default_repo_root().parent
        if parent.exists() and any(parent.glob("*.ipynb")):
            dirs.append(parent)
        deduped: List[Path] = []
        seen = set()
        for d in dirs:
            try:
                resolved = d.resolve()
            except OSError:
                continue
            if resolved not in seen and resolved.exists():
                seen.add(resolved)
                deduped.append(resolved)
        return deduped

    @property
    def oauth_scopes_list(self) -> List[str]:
        return [s.strip() for s in self.google_oauth_scopes.split(",") if s.strip()]


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings


def reset_settings(new_settings: Optional[Settings] = None) -> Settings:
    global _settings
    _settings = new_settings if new_settings is not None else Settings()
    _settings.ensure_dirs()
    return _settings
