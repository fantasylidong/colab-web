from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------- Auth ----------
class AuthStatusResponse(BaseModel):
    needs_setup: bool
    authenticated: bool
    username: Optional[str] = None
    provider_mode: str


class AdminSetupRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=6, max_length=128)


class AdminLoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str


# ---------- Colab Accounts ----------
class OAuthStartRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    tier: str = Field(default="pro_plus")
    monthly_cu_budget: float = Field(default=600.0, ge=0)
    notes: str = ""
    custom_client_id: Optional[str] = None
    custom_client_secret: Optional[str] = None


class OAuthStartResponse(BaseModel):
    flow_id: str
    auth_url: str
    redirect_uri: str
    instructions: str


class OAuthCompleteRequest(BaseModel):
    flow_id: str
    code: str = Field(min_length=4)


class AccountImportADCRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = ""
    tier: str = "pro_plus"
    monthly_cu_budget: float = Field(default=600.0, ge=0)
    notes: str = ""
    adc_json: str = Field(min_length=10, description="Raw authorized_user ADC JSON string")


class AccountUpdateRequest(BaseModel):
    name: Optional[str] = None
    tier: Optional[str] = None
    monthly_cu_budget: Optional[float] = Field(default=None, ge=0)
    notes: Optional[str] = None


class AccountResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    email: str
    tier: str
    status: str
    auth_mode: str
    monthly_cu_budget: float
    estimated_cu_used: float
    notes: str
    active_runtime_count: int = 0
    last_verified_at: Optional[datetime] = None
    created_at: datetime


class AccountUsageResponse(BaseModel):
    balance_cu: float
    usage_rate_cu_per_hour: Optional[float] = None
    checked_at: datetime


# ---------- Notebooks & Presets ----------
class NotebookParamField(BaseModel):
    name: str
    cell_index: int
    param_type: str  # string | integer | number | boolean | choice | raw
    default: Any = None
    choices: List[Any] = Field(default_factory=list)
    section: str = ""
    description: str = ""


class NotebookActionInfo(BaseModel):
    name: str
    label: str
    description: str = ""
    cells: List[int] = Field(default_factory=list)
    default_params: Dict[str, Any] = Field(default_factory=dict)
    exposed_params: List[str] = Field(default_factory=list)


class NotebookInfo(BaseModel):
    id: str
    filename: str
    title: str
    description: str
    path: str
    service_type: str  # comfyui | vllm | llamacpp | ollama | speaches | infinity | xinference | generic
    # What the deployed server can do, e.g. chat / vision / embeddings / rerank / tts / stt / image / video.
    # Drives UI badges and tells API clients which /gateway/v1 routes are meaningful for a bound key.
    capabilities: List[str] = Field(default_factory=list)
    default_gpu: str
    default_port: int
    health_path: str
    requires_drive: bool
    startup_cells: List[int]
    cell_count: int
    params: List[NotebookParamField] = Field(default_factory=list)
    actions: List[NotebookActionInfo] = Field(default_factory=list)
    # Param values to use on a given GPU (manifest ``gpu_params``), applied once the card is known:
    # a fallback launch then runs a configuration that fits the machine it actually got.
    gpu_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class PresetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    notebook_id: str
    gpu_type: str = "H100"
    high_mem: bool = True
    mount_drive: bool = False
    subdomain: str = ""
    idle_timeout_minutes: int = Field(default=25, ge=0, le=1440)
    params: Dict[str, Any] = Field(default_factory=dict)
    env_secrets: Dict[str, str] = Field(default_factory=dict)
    description: str = ""


class PresetResponse(BaseModel):
    id: str
    name: str
    notebook_id: str
    gpu_type: str
    high_mem: bool
    mount_drive: bool
    subdomain: str
    idle_timeout_minutes: int
    params: Dict[str, Any]
    has_env_secrets: bool = False
    description: str
    created_at: datetime


# ---------- Runtimes ----------
class RuntimeLaunchRequest(BaseModel):
    account_id: str
    notebook_id: str
    preset_id: Optional[str] = None
    conversation_id: Optional[str] = None
    session_name: Optional[str] = None
    gpu_type: Optional[str] = None
    high_mem: bool = True
    mount_drive: Optional[bool] = None
    drive_account_id: Optional[str] = None
    gpu_strategy: str = "strict"  # strict | fallback
    gpu_candidates: List[str] = Field(default_factory=list)
    studio_workflows: List[str] = Field(default_factory=list, max_length=12)
    studio_auto_precision: bool = True
    studio_install_plugins: bool = False
    min_vram_gb: int = Field(default=0, ge=0, le=256)
    auto_retry_on_busy: bool = False
    retry_interval_seconds: int = Field(default=15, ge=1, le=300)
    max_queue_minutes: int = Field(default=30, ge=1, le=360)
    subdomain: str = ""
    cf_mode: Optional[str] = None  # none | direct_tunnel | control_plane_proxy
    idle_timeout_minutes: int = Field(default=25, ge=0, le=1440)
    params: Dict[str, Any] = Field(default_factory=dict)
    env_secrets: Dict[str, str] = Field(default_factory=dict)
    secret_ids: List[str] = Field(default_factory=list)
    remember_config: bool = True


class DriveAuthCodeRequest(BaseModel):
    code: str = Field(min_length=2)


class RuntimeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_name: str
    account_id: str
    account_name: str = ""
    notebook_id: str
    preset_id: Optional[str] = None
    conversation_id: Optional[str] = None
    gpu_type: str
    high_mem: bool
    mount_drive: bool
    drive_account_id: str = ""
    gpu_strategy: str = "strict"
    min_vram_gb: int = 0
    status: str
    service_type: str
    remote_port: int
    local_upstream_url: str
    public_url: str
    cf_hostname: str
    cf_mode: str
    service_api_key: str
    drive_auth_url: str
    error_message: str
    idle_timeout_minutes: int
    cu_rate_per_hour: float
    estimated_cu_consumed: float
    started_at: Optional[datetime] = None
    last_activity_at: datetime
    stopped_at: Optional[datetime] = None
    created_at: datetime


class RuntimeLogsResponse(BaseModel):
    runtime_id: str
    status: str
    drive_auth_url: str = ""
    lines: List[str]


class RuntimeMetricsResponse(BaseModel):
    runtime_id: str
    gpu_name: str = ""
    vram_used_mb: Optional[int] = None
    vram_total_mb: Optional[int] = None
    gpu_util_pct: Optional[int] = None
    raw_output: str = ""


# ---------- Conversations & Virtual API Keys ----------
class ConversationCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    account_id: str
    notebook_id: str
    preset_id: Optional[str] = None
    gpu_type: Optional[str] = None
    mount_drive: Optional[bool] = None
    subdomain: str = ""
    model_name: str = "default"
    system_prompt: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    auto_wake: bool = True


class ConversationUpdateRequest(BaseModel):
    title: Optional[str] = None
    account_id: Optional[str] = None
    notebook_id: Optional[str] = None
    gpu_type: Optional[str] = None
    mount_drive: Optional[bool] = None
    subdomain: Optional[str] = None
    model_name: Optional[str] = None
    system_prompt: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    auto_wake: Optional[bool] = None


class ConversationMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str
    role: str
    content: str
    account_id: str
    runtime_id: str
    latency_ms: Optional[int] = None
    created_at: datetime


class ConversationResponse(BaseModel):
    id: str
    title: str
    account_id: str
    account_name: str = ""
    account_email: str = ""
    notebook_id: str
    preset_id: Optional[str] = None
    active_runtime_id: Optional[str] = None
    runtime_status: str = "stopped"
    runtime_public_url: str = ""
    gpu_type: str
    mount_drive: bool
    subdomain: str
    model_name: str
    system_prompt: str
    params: Dict[str, Any] = Field(default_factory=dict)
    auto_wake: bool
    created_at: datetime
    updated_at: datetime


class ConversationChatRequest(BaseModel):
    message: str = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=65536)


class ConversationSpeechRequest(BaseModel):
    """Text to synthesize through the TTS server bound to a conversation."""

    input: str = Field(min_length=1, max_length=20000)
    model: str = ""  # blank = the server's default speech model
    voice: str = ""
    response_format: str = Field(default="mp3", pattern="^(mp3|wav|flac|pcm|opus|aac)$")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


class SpeechVoiceOption(BaseModel):
    name: str
    language: str = ""
    gender: str = ""


class SpeechModelOption(BaseModel):
    id: str
    voices: List[SpeechVoiceOption] = Field(default_factory=list)


class ConversationSpeechOptionsResponse(BaseModel):
    conversation_id: str
    service_type: str
    supports_tts: bool
    runtime_running: bool
    # "upstream" = read from the running server; "defaults" = what the notebook ships with
    source: str = "defaults"
    models: List[SpeechModelOption] = Field(default_factory=list)
    default_model: str = ""
    default_voice: str = ""
    formats: List[str] = Field(default_factory=list)


class SpeechClipResponse(BaseModel):
    id: str
    conversation_id: str
    conversation_title: str = ""
    text: str
    voice: str
    model: str
    mime_type: str
    extension: str
    file_size_bytes: int
    created_at: datetime


class ConversationChatResponse(BaseModel):
    user_message: ConversationMessageResponse
    assistant_message: ConversationMessageResponse
    account_id: str
    runtime_id: str
    auto_woke: bool = False


class VirtualApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class VirtualApiKeyResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    conversation_id: str
    account_id: str
    is_active: bool
    last_used_at: Optional[datetime] = None
    created_at: datetime
    plain_key: Optional[str] = None
    can_reveal: bool = False


class VirtualApiKeyRevealResponse(BaseModel):
    id: str
    name: str
    plain_key: str


# ---------- Cloudflare ----------
class CloudflareConfigUpdateRequest(BaseModel):
    enabled: bool = True
    api_token: Optional[str] = None  # Omit or empty to keep existing token
    account_id: str = ""
    zone_id: str = ""
    base_domain: str = ""
    default_mode: str = "direct_tunnel"  # direct_tunnel | control_plane_proxy
    control_plane_subdomain: str = "colab"


class CloudflareConfigResponse(BaseModel):
    enabled: bool
    has_api_token: bool
    token_preview: str = ""
    account_id: str
    zone_id: str
    base_domain: str
    default_mode: str
    control_plane_subdomain: str
    control_plane_tunnel_id: str
    updated_at: Optional[datetime] = None


class CloudflareTestResponse(BaseModel):
    ok: bool
    token_status: str = ""
    zone_name: str = ""
    tunnel_count: int = 0
    message: str = ""


class TunnelCreateRequest(BaseModel):
    subdomain: str = Field(min_length=1, max_length=120)
    service_url: str = "http://127.0.0.1:8000"
    mode: str = "direct_tunnel"


class TunnelRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tunnel_id: str
    tunnel_name: str
    hostname: str
    dns_record_id: str
    service_url: str
    runtime_id: Optional[str] = None
    mode: str
    status: str
    created_at: datetime
    tunnel_token: Optional[str] = None


# ---------- Saved Secrets Vault, Last Configs & Encrypted Backup ----------
class SavedSecretCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    env_key: str = Field(min_length=1, max_length=120)
    category: str = Field(default="custom")  # huggingface | tunnel | llm_api | custom
    value: str = Field(min_length=1)
    auto_inject: bool = True
    description: str = ""


class SavedSecretUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    env_key: Optional[str] = Field(default=None, min_length=1, max_length=120)
    category: Optional[str] = None
    value: Optional[str] = None  # Omit or empty to keep existing secret value
    auto_inject: Optional[bool] = None
    description: Optional[str] = None


class SavedSecretResponse(BaseModel):
    id: str
    name: str
    env_key: str
    category: str
    value_preview: str
    auto_inject: bool
    description: str
    created_at: datetime
    updated_at: datetime


class SavedSecretRevealResponse(BaseModel):
    id: str
    name: str
    env_key: str
    plain_value: str


class NotebookLastConfigResponse(BaseModel):
    notebook_id: str
    account_id: str
    gpu_type: str
    high_mem: bool
    mount_drive: bool
    subdomain: str
    cf_mode: str
    idle_timeout_minutes: int
    params: Dict[str, Any] = Field(default_factory=dict)
    secret_ids: List[str] = Field(default_factory=list)
    updated_at: datetime


class BackupExportRequest(BaseModel):
    passphrase: str = Field(min_length=6, max_length=128)
    include_accounts: bool = True
    include_cloudflare: bool = True
    include_secrets: bool = True
    include_presets: bool = True
    include_conversations: bool = True


class BackupExportResponse(BaseModel):
    filename: str
    summary: Dict[str, int]
    bundle: Dict[str, Any]


class BackupImportRequest(BaseModel):
    passphrase: str = Field(min_length=6, max_length=128)
    bundle: Dict[str, Any]
    conflict_strategy: str = Field(default="merge")  # merge | overwrite


class BackupImportResponse(BaseModel):
    imported: Dict[str, int]
    updated: Dict[str, int]
    skipped: Dict[str, int]
    warnings: List[str] = Field(default_factory=list)


class EnvSnippetRequest(BaseModel):
    include_secrets: bool = False


class EnvSnippetResponse(BaseModel):
    content: str
    masked: bool


# ---------- AI Agent Control Keys, Remote Exec & ComfyUI Bridge ----------
class AgentApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    scopes: List[str] = Field(default_factory=lambda: ["read", "control", "exec", "comfyui"])


class AgentApiKeyResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    scopes: List[str]
    is_active: bool
    last_used_at: Optional[datetime] = None
    created_at: datetime
    plain_key: Optional[str] = None
    can_reveal: bool = False


class AgentApiKeyRevealResponse(BaseModel):
    id: str
    name: str
    plain_key: str


class RuntimeEventItem(BaseModel):
    timestamp: str
    event: str
    data: Dict[str, Any] = Field(default_factory=dict)


class RuntimeExecCodeRequest(BaseModel):
    code: str = Field(min_length=1)


class RuntimeExecActionRequest(BaseModel):
    action: str = Field(min_length=1, max_length=100)
    params: Dict[str, Any] = Field(default_factory=dict)
    env_secrets: Dict[str, str] = Field(default_factory=dict)


class RuntimeExecCellsRequest(BaseModel):
    cells: List[int] = Field(min_length=1)
    params: Dict[str, Any] = Field(default_factory=dict)
    env_secrets: Dict[str, str] = Field(default_factory=dict)


class RuntimeExecResponse(BaseModel):
    runtime_id: str
    ok: bool
    exit_code: int = 0
    action: Optional[str] = None
    cells: List[int] = Field(default_factory=list)
    output: str = ""
    events: List[RuntimeEventItem] = Field(default_factory=list)


class ComfyWorkflowInfo(BaseModel):
    name: str
    path: str = ""
    source: str = "comfyui"


class ComfyQueueStatusResponse(BaseModel):
    runtime_id: str
    queue_running: int = 0
    queue_pending: int = 0
    gpu_name: str = ""
    vram_free_mb: Optional[int] = None
    vram_total_mb: Optional[int] = None
    raw_stats: Dict[str, Any] = Field(default_factory=dict)


class ComfyQueueWorkflowRequest(BaseModel):
    workflow_name: Optional[str] = None
    workflow_json: Optional[Dict[str, Any]] = None
    positive_prompt: Optional[str] = None
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    steps: Optional[int] = Field(default=None, ge=1, le=200)
    width: Optional[int] = Field(default=None, ge=64, le=4096)
    height: Optional[int] = Field(default=None, ge=64, le=4096)
    frames: Optional[int] = Field(default=None, ge=1, le=512)
    node_overrides: Dict[str, Any] = Field(default_factory=dict)


class ComfyQueueWorkflowResponse(BaseModel):
    runtime_id: str
    prompt_id: str
    queue_number: Optional[int] = None
    workflow_name: str = ""
    patched_fields: List[str] = Field(default_factory=list)
    status: str = "queued"


class ComfyOutputArtifact(BaseModel):
    node_id: str
    kind: str  # video | image | gif | audio | file
    filename: str
    subfolder: str = ""
    media_type: str = "output"
    view_url: str = ""


class ComfyJobResultResponse(BaseModel):
    runtime_id: str
    prompt_id: str
    status: str  # queued | running | completed | error | not_found
    outputs: List[ComfyOutputArtifact] = Field(default_factory=list)
    messages: List[Any] = Field(default_factory=list)


# ---------- Creative Studio (Projects, Workflows, Snapshot Tasks, Gallery, Parsers) ----------
class StudioProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    drive_folder: str = ""


class StudioProjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = None
    drive_folder: Optional[str] = None


class StudioProjectResponse(BaseModel):
    id: str
    name: str
    description: str
    drive_folder: str
    asset_count: int = 0
    created_at: datetime
    updated_at: datetime


class StudioLoraSlot(BaseModel):
    node_id: str = ""
    name: str
    strength_model: float = 1.0
    strength_clip: float = 1.0
    enabled: bool = True


class StudioWorkflowCreateRequest(BaseModel):
    slug: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=160)
    category: str = "custom"  # video | image | upscale | inpaint | custom
    engine_family: str = "generic"
    description: str = ""
    workflow_json: Dict[str, Any] = Field(default_factory=dict)
    default_params: Dict[str, Any] = Field(default_factory=dict)
    lora_slots: List[StudioLoraSlot] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    # Optional explicit parameter mapping for an API-format graph, e.g.
    # {"prompt": "6.text", "seed": ["11.seed", "30.seed"]}. See StudioWorkflowResponse.param_mapping.
    param_mapping: Dict[str, Any] = Field(default_factory=dict)


class StudioWorkflowGraphUpdateRequest(BaseModel):
    """Replace a workflow's node graph: ComfyUI API format, or the editor's saved JSON."""

    workflow_json: Dict[str, Any]
    # The mapping belongs to the graph: replacing the graph drops the old mapping unless a new one
    # is sent along.
    param_mapping: Dict[str, Any] = Field(default_factory=dict)


class StudioWorkflowResponse(BaseModel):
    id: str
    slug: str
    name: str
    category: str
    engine_family: str
    description: str
    workflow_json: Dict[str, Any] = Field(default_factory=dict)
    default_params: Dict[str, Any] = Field(default_factory=dict)
    lora_slots: List[StudioLoraSlot] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    is_builtin: bool = False
    # Where the runnable node graph comes from on a real ComfyUI:
    #   api            - an executable API-format graph is stored with the workflow
    #   editor         - an editor-format workflow is stored and converted at dispatch time
    #   comfy_template - the engine's workflow file saved on the ComfyUI machine (see comfy_templates)
    #   none           - nothing runnable yet: a workflow JSON must be imported
    graph_source: str = "none"
    comfy_templates: List[str] = Field(default_factory=list)
    # {param: ["<node_id>.<input>", ...]}. When present, a task writes exactly these node inputs
    # (anything else needs node_overrides); when empty, parameters are matched to inputs by name.
    param_mapping: Dict[str, List[str]] = Field(default_factory=dict)
    # Model files the stored graph loads: [{"folder": "loras", "name": "x.safetensors"}].
    required_models: List[Dict[str, str]] = Field(default_factory=list)
    preparation: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class TrackPoint(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class StudioTaskCreateRequest(BaseModel):
    workflow_slug: str
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    runtime_id: Optional[str] = None
    account_id: Optional[str] = None
    title: str = ""
    prompt: str = ""
    negative_prompt: str = ""
    width: Optional[int] = Field(default=None, ge=64, le=8192)
    height: Optional[int] = Field(default=None, ge=64, le=8192)
    steps: Optional[int] = Field(default=None, ge=1, le=200)
    cfg: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    shift: Optional[float] = Field(default=None, ge=0.1, le=20.0)
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    seed: Optional[int] = None
    frames: Optional[int] = Field(default=None, ge=1, le=3600)
    fps: Optional[int] = Field(default=None, ge=1, le=120)
    rife_fps: Optional[int] = Field(default=None, ge=0, le=120)
    crf: Optional[int] = Field(default=None, ge=0, le=35)
    denoise: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    grow_mask_by: Optional[int] = Field(default=None, ge=0, le=128)
    seedvr2_preset: Optional[str] = None  # full_hd | balanced | low_vram
    moss_variant: Optional[str] = None  # base | sft
    # MiniMax H3 tail continuation: how many closing frames of the previous clip guide the new one (17k+5).
    guide_tail_frames: Optional[int] = Field(default=None, ge=5, le=3600)
    reference_asset_ids: List[str] = Field(default_factory=list)
    mask_asset_id: Optional[str] = None
    loras: List[StudioLoraSlot] = Field(default_factory=list)
    node_overrides: Dict[str, Any] = Field(default_factory=dict)
    auto_dispatch: bool = True
    auto_precision: bool = False
    media: Dict[str, str] = Field(default_factory=dict, max_length=5)
    start_sec: Optional[float] = Field(default=None, ge=0, le=100000)
    duration_sec: Optional[float] = Field(default=None, ge=0, le=1000)
    scale_by: Optional[float] = Field(default=None, ge=0.25, le=8)
    multiplier: Optional[int] = Field(default=None, ge=2, le=16)
    bpm: Optional[int] = Field(default=None, ge=10, le=300)
    lyrics: Optional[str] = Field(default=None, max_length=16384)
    mask_prompt: Optional[str] = Field(default=None, max_length=512)
    tracks: List[List[TrackPoint]] = Field(default_factory=list, max_length=16)
    postprocess: List[str] = Field(default_factory=list, max_length=3)
    segment_sec: Optional[int] = Field(default=None, ge=1, le=120)


class StudioTaskBatchCreateRequest(BaseModel):
    tasks: List[StudioTaskCreateRequest] = Field(min_length=1)


class StudioTaskResponse(BaseModel):
    id: str
    project_id: Optional[str] = None
    project_name: str = ""
    account_id: str
    runtime_id: Optional[str] = None
    workflow_slug: str
    workflow_name: str
    title: str
    status: str
    prompt: str
    negative_prompt: str
    dispatch_when_ready: bool = False
    params_snapshot: Dict[str, Any] = Field(default_factory=dict)
    alignment_notes: List[str] = Field(default_factory=list)
    remote_prompt_id: str = ""
    progress_pct: int = 0
    stage_timings: Dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    asset_ids: List[str] = Field(default_factory=list)
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class GalleryClip(BaseModel):
    asset_id: str = Field(min_length=1, max_length=32)
    start_sec: float = Field(default=0, ge=0, le=100000)
    duration_sec: float = Field(default=0, ge=0, le=1200)


class GalleryEditRequest(BaseModel):
    clips: List[GalleryClip] = Field(min_length=1, max_length=12)
    speed: Literal[0.5, 1, 2] = 1
    project_id: Optional[str] = None


class GalleryAssetResponse(BaseModel):
    id: str
    project_id: Optional[str] = None
    project_name: str = ""
    task_id: Optional[str] = None
    runtime_id: str
    account_name: str
    workflow_slug: str
    workflow_name: str
    kind: str
    filename: str
    media_url: str
    remote_url: str
    mime_type: str
    width: Optional[int] = None
    height: Optional[int] = None
    duration_sec: Optional[float] = None
    file_size_bytes: int
    prompt: str
    negative_prompt: str
    params: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    is_favorite: bool
    created_at: datetime


class GalleryAssetUpdateRequest(BaseModel):
    project_id: Optional[str] = None
    is_favorite: Optional[bool] = None
    tags: Optional[List[str]] = None


class GalleryBulkMoveRequest(BaseModel):
    asset_ids: List[str] = Field(min_length=1)
    project_id: Optional[str] = None


class GalleryZipRequest(BaseModel):
    asset_ids: List[str] = Field(min_length=1)
    include_metadata_json: bool = True


class PromptParseRequest(BaseModel):
    raw_text: str = Field(min_length=1)
    default_workflow_slug: str = "moss-image-sft"


class ParsedPromptShot(BaseModel):
    index: int
    title: str
    prompt: str
    negative_prompt: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    shift: Optional[float] = None
    seed: Optional[int] = None
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    frames: Optional[int] = None
    loras: List[StudioLoraSlot] = Field(default_factory=list)


class PromptParseResponse(BaseModel):
    shots: List[ParsedPromptShot]
    warnings: List[str] = Field(default_factory=list)
