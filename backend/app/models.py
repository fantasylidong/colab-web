from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class UTCDateTime(TypeDecorator):
    """Stores timezone-aware UTC datetimes and always returns UTC-aware datetimes even on SQLite."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: Optional[datetime], dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value: Optional[datetime], dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class AdminUser(Base):
    __tablename__ = "admin_users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class ColabAccount(Base):
    __tablename__ = "colab_accounts"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    tier: Mapped[str] = mapped_column(String(32), default="pro_plus", nullable=False)  # free | pro | pro_plus | ultra
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)  # pending | active | expired | error
    auth_mode: Mapped[str] = mapped_column(String(32), default="adc", nullable=False)  # adc | oauth2
    encrypted_credentials: Mapped[str] = mapped_column(Text, default="", nullable=False)
    monthly_cu_budget: Mapped[float] = mapped_column(Float, default=600.0, nullable=False)
    estimated_cu_used: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    last_verified_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )

    runtimes: Mapped[list["RuntimeInstance"]] = relationship(
        "RuntimeInstance", back_populates="account", cascade="all, delete-orphan"
    )
    conversations: Mapped[list["Conversation"]] = relationship(
        "Conversation", back_populates="account"
    )


class NotebookPreset(Base):
    __tablename__ = "notebook_presets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    notebook_id: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    gpu_type: Mapped[str] = mapped_column(String(32), default="H100", nullable=False)
    high_mem: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    mount_drive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    subdomain: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    idle_timeout_minutes: Mapped[int] = mapped_column(Integer, default=25, nullable=False)
    params_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    env_secrets_encrypted: Mapped[str] = mapped_column(Text, default="", nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )


class RuntimeInstance(Base):
    __tablename__ = "runtime_instances"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    session_name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    account_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("colab_accounts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    notebook_id: Mapped[str] = mapped_column(String(160), nullable=False)
    preset_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)

    gpu_type: Mapped[str] = mapped_column(String(32), default="H100", nullable=False)
    high_mem: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    mount_drive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    drive_account_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    gpu_strategy: Mapped[str] = mapped_column(String(32), default="strict", nullable=False)  # strict | fallback
    min_vram_gb: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="provisioning", nullable=False, index=True
    )  # queuing_gpu | provisioning | waiting_drive_auth | launching_notebook | running | stopping | stopped | error

    service_type: Mapped[str] = mapped_column(String(32), default="generic", nullable=False)  # comfyui | vllm | llamacpp | generic
    remote_port: Mapped[int] = mapped_column(Integer, default=8000, nullable=False)
    local_proxy_port: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    local_upstream_url: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    public_url: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    cf_hostname: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    cf_tunnel_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    cf_dns_record_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    cf_mode: Mapped[str] = mapped_column(String(32), default="none", nullable=False)  # none | direct_tunnel | control_plane_proxy

    service_api_key: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    drive_auth_url: Mapped[str] = mapped_column(Text, default="", nullable=False)
    params_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    idle_timeout_minutes: Mapped[int] = mapped_column(Integer, default=25, nullable=False)

    cu_rate_per_hour: Mapped[float] = mapped_column(Float, default=8.7, nullable=False)
    estimated_cu_consumed: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    allocated_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    last_activity_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    stopped_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    account: Mapped["ColabAccount"] = relationship("ColabAccount", back_populates="runtimes")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    account_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("colab_accounts.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    notebook_id: Mapped[str] = mapped_column(String(160), nullable=False)
    preset_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    active_runtime_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    gpu_type: Mapped[str] = mapped_column(String(32), default="H100", nullable=False)
    mount_drive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    subdomain: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    model_name: Mapped[str] = mapped_column(String(200), default="default", nullable=False)
    system_prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    params_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    auto_wake: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )

    account: Mapped["ColabAccount"] = relationship("ColabAccount", back_populates="conversations")
    messages: Mapped[list["ConversationMessage"]] = relationship(
        "ConversationMessage", back_populates="conversation", cascade="all, delete-orphan"
    )
    api_keys: Mapped[list["VirtualApiKey"]] = relationship(
        "VirtualApiKey", back_populates="conversation", cascade="all, delete-orphan"
    )


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    conversation_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(24), nullable=False)  # system | user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    account_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    runtime_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")


class VirtualApiKey(Base):
    __tablename__ = "virtual_api_keys"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    encrypted_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    conversation_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    account_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="api_keys")


class CloudflareConfig(Base):
    __tablename__ = "cloudflare_config"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    encrypted_api_token: Mapped[str] = mapped_column(Text, default="", nullable=False)
    account_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    zone_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    base_domain: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    default_mode: Mapped[str] = mapped_column(
        String(32), default="direct_tunnel", nullable=False
    )  # direct_tunnel | control_plane_proxy
    control_plane_subdomain: Mapped[str] = mapped_column(String(120), default="colab", nullable=False)
    control_plane_tunnel_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )


class TunnelRecord(Base):
    __tablename__ = "tunnel_records"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    tunnel_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    tunnel_name: Mapped[str] = mapped_column(String(120), nullable=False)
    hostname: Mapped[str] = mapped_column(String(255), nullable=False)
    dns_record_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    service_url: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    runtime_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    mode: Mapped[str] = mapped_column(String(32), default="direct_tunnel", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class SavedSecret(Base):
    __tablename__ = "saved_secrets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    env_key: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    category: Mapped[str] = mapped_column(
        String(32), default="custom", nullable=False
    )  # huggingface | tunnel | llm_api | custom
    encrypted_value: Mapped[str] = mapped_column(Text, nullable=False)
    auto_inject: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )


class NotebookLastConfig(Base):
    __tablename__ = "notebook_last_configs"

    notebook_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    account_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    gpu_type: Mapped[str] = mapped_column(String(32), default="H100", nullable=False)
    high_mem: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    mount_drive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    subdomain: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    cf_mode: Mapped[str] = mapped_column(String(32), default="direct_tunnel", nullable=False)
    idle_timeout_minutes: Mapped[int] = mapped_column(Integer, default=25, nullable=False)
    params_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    secret_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )


class AgentApiKey(Base):
    __tablename__ = "agent_api_keys"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    encrypted_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    scopes_json: Mapped[str] = mapped_column(
        Text, default='["read","control","exec","comfyui"]', nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


# ---------- Creative Studio (Projects, Workflows, Snapshot Tasks, Offline Gallery) ----------


class StudioProject(Base):
    __tablename__ = "studio_projects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    drive_folder: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)


class StudioWorkflow(Base):
    __tablename__ = "studio_workflows"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(
        String(32), default="video", nullable=False, index=True
    )  # video | image | upscale | inpaint | custom
    engine_family: Mapped[str] = mapped_column(
        String(48), default="generic", nullable=False
    )  # minimax_h3 | wan22 | ltx25 | hunyuan15 | moss | sdxl | seedvr2 | generic
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    workflow_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    default_params_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    lora_slots_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    tags_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    # {param: ["<node_id>.<input>", ...]}: the node inputs each parameter controls. When set, only
    # these inputs are written; without it parameters are matched to inputs by name.
    param_mapping_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    # Fingerprint of the bundled graph + mapping this row was last seeded from ("" = not bundled).
    bundled_digest: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    is_builtin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)


class StudioTask(Base):
    __tablename__ = "studio_tasks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    account_id: Mapped[str] = mapped_column(String(32), default="", nullable=False, index=True)
    runtime_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    workflow_slug: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    workflow_name: Mapped[str] = mapped_column(String(160), default="", nullable=False)
    title: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="queued", nullable=False, index=True
    )  # queued | running | completed | failed | canceled
    prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    negative_prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    params_snapshot_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    frozen_graph_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    remote_prompt_id: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stage_timings_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime(), nullable=True)


class GalleryAsset(Base):
    __tablename__ = "gallery_assets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    task_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    runtime_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    account_name: Mapped[str] = mapped_column(String(100), default="", nullable=False)
    workflow_slug: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    workflow_name: Mapped[str] = mapped_column(String(160), default="", nullable=False)
    kind: Mapped[str] = mapped_column(String(24), default="image", nullable=False, index=True)  # image | video | gif | mask
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    local_path: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    remote_url: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), default="image/png", nullable=False)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    duration_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    negative_prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    params_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    tags_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    is_favorite: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, index=True)


class SpeechClip(Base):
    """Audio generated on the speech page, kept on disk so it survives a page reload."""

    __tablename__ = "speech_clips"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    conversation_id: Mapped[str] = mapped_column(String(32), default="", nullable=False, index=True)
    account_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    voice: Mapped[str] = mapped_column(String(160), default="", nullable=False)
    model: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), default="audio/mpeg", nullable=False)
    extension: Mapped[str] = mapped_column(String(16), default="mp3", nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, index=True)
