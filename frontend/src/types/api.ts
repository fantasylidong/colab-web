// TypeScript contracts strictly matching backend/app/schemas.py

export type NavTab =
  | 'dashboard'
  | 'studio'
  | 'speech'
  | 'conversations'
  | 'accounts'
  | 'notebooks'
  | 'runtimes'
  | 'cloudflare'
  | 'settings';

// ---------- Health ----------
export interface HealthResponse {
  status: string;
  provider_mode?: string;
  version?: string;
}

// ---------- Auth ----------
export interface AuthStatusResponse {
  needs_setup: boolean;
  authenticated: boolean;
  username: string | null;
  provider_mode: string;
}

export interface AdminSetupRequest {
  username: string;
  password: string;
}

export interface AdminLoginRequest {
  username: string;
  password: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  username: string;
}

export interface AuthMeResponse {
  id?: string;
  username: string;
  is_active?: boolean;
}

// ---------- Colab Accounts ----------
export type AccountTier = 'ultra' | 'pro_plus' | 'pro' | 'free' | string;

export interface OAuthStartRequest {
  name: string;
  tier?: string;
  monthly_cu_budget?: number;
  notes?: string;
  custom_client_id?: string | null;
  custom_client_secret?: string | null;
}

export interface OAuthStartResponse {
  flow_id: string;
  auth_url: string;
  redirect_uri: string;
  instructions: string;
}

export interface OAuthCompleteRequest {
  flow_id: string;
  code: string;
}

export interface AccountImportADCRequest {
  name: string;
  email?: string;
  tier?: string;
  monthly_cu_budget?: number;
  notes?: string;
  adc_json: string;
}

export interface AccountUpdateRequest {
  name?: string | null;
  tier?: string | null;
  monthly_cu_budget?: number | null;
  notes?: string | null;
}

export interface AccountResponse {
  id: string;
  name: string;
  email: string;
  tier: AccountTier;
  status: string;
  auth_mode: string;
  monthly_cu_budget: number;
  estimated_cu_used: number;
  notes: string;
  active_runtime_count: number;
  last_verified_at: string | null;
  created_at: string;
}

export interface AccountUsageResponse {
  balance_cu: number;
  usage_rate_cu_per_hour: number | null;
  checked_at: string;
}

export interface AccountVerifyResponse {
  ok?: boolean;
  valid?: boolean;
  status?: string;
  email?: string;
  message?: string;
  detail?: string;
  account?: AccountResponse;
}

// ---------- Notebooks & Presets ----------
export type ParamFieldType = 'string' | 'integer' | 'number' | 'boolean' | 'choice' | 'raw' | string;

export interface NotebookParamField {
  name: string;
  cell_index: number;
  param_type: ParamFieldType;
  default: unknown;
  choices: unknown[];
  section: string;
  description: string;
}

export type ServiceType =
  | 'comfyui'
  | 'vllm'
  | 'llamacpp'
  | 'ollama'
  | 'speaches'
  | 'infinity'
  | 'xinference'
  | 'generic'
  | string;

/** What a deployed server can do; drives badges and which gateway routes are worth showing. */
export type Capability =
  | 'chat'
  | 'completions'
  | 'anthropic'
  | 'responses'
  | 'vision'
  | 'tools'
  | 'embeddings'
  | 'rerank'
  | 'tts'
  | 'stt'
  | 'image'
  | 'video'
  | string;

export interface NotebookActionInfo {
  name: string;
  label: string;
  description: string;
  cells: number[];
  default_params: Record<string, unknown>;
  exposed_params: string[];
}

export interface NotebookInfo {
  id: string;
  filename: string;
  title: string;
  description: string;
  path: string;
  service_type: ServiceType;
  capabilities?: Capability[];
  default_gpu: string;
  default_port: number;
  health_path: string;
  requires_drive: boolean;
  startup_cells: number[];
  cell_count: number;
  params: NotebookParamField[];
  actions?: NotebookActionInfo[];
}

export interface PresetCreateRequest {
  name: string;
  notebook_id: string;
  gpu_type?: string;
  high_mem?: boolean;
  mount_drive?: boolean;
  subdomain?: string;
  idle_timeout_minutes?: number;
  params?: Record<string, unknown>;
  env_secrets?: Record<string, string>;
  description?: string;
}

export interface PresetResponse {
  id: string;
  name: string;
  notebook_id: string;
  gpu_type: string;
  high_mem: boolean;
  mount_drive: boolean;
  subdomain: string;
  idle_timeout_minutes: number;
  params: Record<string, unknown>;
  has_env_secrets: boolean;
  description: string;
  created_at: string;
}

// ---------- Runtimes ----------
export type CloudflareMode = 'none' | 'direct_tunnel' | 'control_plane_proxy' | string;

export interface RuntimeLaunchRequest {
  account_id: string;
  notebook_id: string;
  preset_id?: string | null;
  conversation_id?: string | null;
  session_name?: string | null;
  gpu_type?: string | null;
  high_mem?: boolean;
  mount_drive?: boolean | null;
  drive_account_id?: string | null;
  gpu_strategy?: 'strict' | 'fallback';
  gpu_candidates?: string[];
  studio_workflows?: string[];
  studio_auto_precision?: boolean;
  studio_install_plugins?: boolean;
  min_vram_gb?: number;
  auto_retry_on_busy?: boolean;
  retry_interval_seconds?: number;
  max_queue_minutes?: number;
  subdomain?: string;
  cf_mode?: CloudflareMode | null;
  idle_timeout_minutes?: number;
  params?: Record<string, unknown>;
  env_secrets?: Record<string, string>;
  secret_ids?: string[];
  remember_config?: boolean;
}

export interface DriveAuthCodeRequest {
  code: string;
}

export interface RuntimeResponse {
  id: string;
  session_name: string;
  account_id: string;
  account_name: string;
  notebook_id: string;
  preset_id: string | null;
  conversation_id: string | null;
  gpu_type: string;
  high_mem: boolean;
  mount_drive: boolean;
  drive_account_id?: string;
  gpu_strategy?: string;
  min_vram_gb?: number;
  status: string;
  service_type: ServiceType;
  remote_port: number;
  local_upstream_url: string;
  public_url: string;
  cf_hostname: string;
  cf_mode: CloudflareMode;
  service_api_key: string;
  drive_auth_url: string;
  error_message: string;
  idle_timeout_minutes: number;
  cu_rate_per_hour: number;
  estimated_cu_consumed: number;
  started_at: string | null;
  last_activity_at: string;
  stopped_at: string | null;
  created_at: string;
}

export interface RuntimeLogsResponse {
  runtime_id: string;
  status: string;
  drive_auth_url: string;
  lines: string[];
}

export interface RuntimeMetricsResponse {
  runtime_id: string;
  gpu_name: string;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  gpu_util_pct: number | null;
  raw_output: string;
}

// ---------- Conversations & Virtual API Keys ----------
export interface ConversationCreateRequest {
  title: string;
  account_id: string;
  notebook_id: string;
  preset_id?: string | null;
  gpu_type?: string | null;
  mount_drive?: boolean | null;
  subdomain?: string;
  model_name?: string;
  system_prompt?: string;
  params?: Record<string, unknown>;
  auto_wake?: boolean;
}

export interface ConversationUpdateRequest {
  title?: string | null;
  account_id?: string | null;
  notebook_id?: string | null;
  gpu_type?: string | null;
  mount_drive?: boolean | null;
  subdomain?: string | null;
  model_name?: string | null;
  system_prompt?: string | null;
  params?: Record<string, unknown> | null;
  auto_wake?: boolean | null;
}

export interface ConversationMessageResponse {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'system' | string;
  content: string;
  account_id: string;
  runtime_id: string;
  latency_ms: number | null;
  created_at: string;
}

export interface ConversationResponse {
  id: string;
  title: string;
  account_id: string;
  account_name: string;
  account_email: string;
  notebook_id: string;
  preset_id: string | null;
  active_runtime_id: string | null;
  runtime_status: string;
  runtime_public_url: string;
  gpu_type: string;
  mount_drive: boolean;
  subdomain: string;
  model_name: string;
  system_prompt: string;
  params: Record<string, unknown>;
  auto_wake: boolean;
  created_at: string;
  updated_at: string;
}

export interface ConversationSpeechRequest {
  input: string;
  model?: string;
  voice?: string;
  response_format?: string;
  speed?: number;
}

export interface SpeechVoiceOption {
  name: string;
  language: string;
  gender: string;
}

export interface SpeechModelOption {
  id: string;
  voices: SpeechVoiceOption[];
}

export interface ConversationSpeechOptionsResponse {
  conversation_id: string;
  service_type: string;
  supports_tts: boolean;
  runtime_running: boolean;
  source: 'upstream' | 'defaults' | string;
  models: SpeechModelOption[];
  default_model: string;
  default_voice: string;
  formats: string[];
}

export interface SpeechClipResponse {
  id: string;
  conversation_id: string;
  conversation_title: string;
  text: string;
  voice: string;
  model: string;
  mime_type: string;
  extension: string;
  file_size_bytes: number;
  created_at: string;
}

export interface ConversationChatRequest {
  message: string;
  temperature?: number;
  max_tokens?: number;
}

export interface ConversationChatResponse {
  user_message: ConversationMessageResponse;
  assistant_message: ConversationMessageResponse;
  account_id: string;
  runtime_id: string;
  auto_woke: boolean;
}

export interface VirtualApiKeyCreateRequest {
  name: string;
}

export interface VirtualApiKeyResponse {
  id: string;
  name: string;
  key_prefix: string;
  conversation_id: string;
  account_id: string;
  is_active: boolean;
  last_used_at: string | null;
  created_at: string;
  plain_key: string | null;
  can_reveal?: boolean;
}

export interface VirtualApiKeyRevealResponse {
  id: string;
  name: string;
  plain_key: string;
}

// ---------- Cloudflare ----------
export interface CloudflareConfigUpdateRequest {
  enabled: boolean;
  api_token?: string | null;
  account_id: string;
  zone_id: string;
  base_domain: string;
  default_mode: string;
  control_plane_subdomain: string;
}

export interface CloudflareConfigResponse {
  enabled: boolean;
  has_api_token: boolean;
  token_preview: string;
  account_id: string;
  zone_id: string;
  base_domain: string;
  default_mode: string;
  control_plane_subdomain: string;
  control_plane_tunnel_id: string;
  updated_at: string | null;
}

export interface CloudflareTestResponse {
  ok: boolean;
  token_status: string;
  zone_name: string;
  tunnel_count: number;
  message: string;
}

export interface TunnelCreateRequest {
  subdomain: string;
  service_url?: string;
  mode?: string;
}

export interface TunnelRecordResponse {
  id: string;
  tunnel_id: string;
  tunnel_name: string;
  hostname: string;
  dns_record_id: string;
  service_url: string;
  runtime_id: string | null;
  mode: string;
  status: string;
  created_at: string;
  tunnel_token: string | null;
}

// ---------- Saved Secrets Vault, Last Configs & Encrypted Backup ----------
export type SecretCategory = 'huggingface' | 'tunnel' | 'llm_api' | 'custom' | string;

export interface SavedSecretCreateRequest {
  name: string;
  env_key: string;
  category?: SecretCategory;
  value: string;
  auto_inject?: boolean;
  description?: string;
}

export interface SavedSecretUpdateRequest {
  name?: string;
  env_key?: string;
  category?: SecretCategory;
  value?: string;
  auto_inject?: boolean;
  description?: string;
}

export interface SavedSecretResponse {
  id: string;
  name: string;
  env_key: string;
  category: SecretCategory;
  value_preview: string;
  auto_inject: boolean;
  description: string;
  created_at: string;
  updated_at: string;
}

export interface SavedSecretRevealResponse {
  id: string;
  name: string;
  env_key: string;
  plain_value: string;
}

export interface NotebookLastConfigResponse {
  notebook_id: string;
  account_id: string;
  gpu_type: string;
  high_mem: boolean;
  mount_drive: boolean;
  subdomain: string;
  cf_mode: CloudflareMode;
  idle_timeout_minutes: number;
  params: Record<string, unknown>;
  secret_ids: string[];
  updated_at: string;
}

export interface BackupExportRequest {
  passphrase: string;
  include_accounts?: boolean;
  include_cloudflare?: boolean;
  include_secrets?: boolean;
  include_presets?: boolean;
  include_conversations?: boolean;
}

export interface BackupExportResponse {
  filename: string;
  summary: Record<string, number>;
  bundle: Record<string, unknown>;
}

export interface BackupImportRequest {
  passphrase: string;
  bundle: Record<string, unknown>;
  conflict_strategy?: 'merge' | 'overwrite';
}

export interface BackupImportResponse {
  imported: Record<string, number>;
  updated: Record<string, number>;
  skipped: Record<string, number>;
  warnings: string[];
}

export interface EnvSnippetRequest {
  include_secrets?: boolean;
}

export interface EnvSnippetResponse {
  content: string;
  masked: boolean;
}

// ---------- AI Agent Control Keys, MCP, Remote Exec & ComfyUI Bridge ----------
export interface AgentApiKeyCreateRequest {
  name: string;
  scopes: string[];
}

export interface AgentApiKeyResponse {
  id: string;
  name: string;
  key_prefix: string;
  scopes: string[];
  is_active: boolean;
  last_used_at: string | null;
  created_at: string;
  plain_key: string | null;
  can_reveal?: boolean;
}

export interface AgentApiKeyRevealResponse {
  id: string;
  name: string;
  plain_key: string;
}

export interface McpToolSummary {
  name: string;
  scope: string;
  description: string;
}

export interface McpToolsListResponse {
  server: { name: string; version: string };
  protocol_version: string;
  endpoint: string;
  tools: McpToolSummary[];
}

export interface RuntimeEventItem {
  timestamp: string;
  event: string;
  data: Record<string, unknown>;
}

export interface RuntimeExecResponse {
  runtime_id: string;
  ok: boolean;
  exit_code: number;
  action: string | null;
  cells: number[];
  output: string;
  events: RuntimeEventItem[];
}

export interface ComfyWorkflowInfo {
  name: string;
  path: string;
  source: string;
}

export interface ComfyQueueStatusResponse {
  runtime_id: string;
  queue_running: number;
  queue_pending: number;
  gpu_name: string;
  vram_free_mb: number | null;
  vram_total_mb: number | null;
  raw_stats: Record<string, unknown>;
}

export interface ComfyQueueWorkflowRequest {
  workflow_name?: string;
  workflow_json?: Record<string, unknown>;
  positive_prompt?: string;
  negative_prompt?: string;
  seed?: number;
  steps?: number;
  width?: number;
  height?: number;
  frames?: number;
  node_overrides?: Record<string, unknown>;
}

export interface ComfyQueueWorkflowResponse {
  runtime_id: string;
  prompt_id: string;
  queue_number: number | null;
  workflow_name: string;
  patched_fields: string[];
  status: string;
}

export interface ComfyOutputArtifact {
  node_id: string;
  kind: string;
  filename: string;
  subfolder: string;
  media_type: string;
  view_url: string;
}

export interface ComfyJobResultResponse {
  runtime_id: string;
  prompt_id: string;
  status: string;
  outputs: ComfyOutputArtifact[];
  messages: unknown[];
}

// ---------- Creative Studio (Projects, Workflows, Snapshot Tasks, Offline Gallery) ----------
export interface StudioProjectCreateRequest {
  name: string;
  description?: string;
  drive_folder?: string;
}

export interface StudioProjectResponse {
  id: string;
  name: string;
  description: string;
  drive_folder: string;
  asset_count: number;
  created_at: string;
  updated_at: string;
}

export interface StudioLoraSlot {
  node_id?: string;
  name: string;
  strength_model: number;
  strength_clip: number;
  enabled: boolean;
}

export interface StudioWorkflowCreateRequest {
  slug: string;
  name: string;
  category: string;
  engine_family: string;
  description?: string;
  workflow_json: Record<string, unknown>;
  default_params?: Record<string, unknown>;
  lora_slots?: StudioLoraSlot[];
  tags?: string[];
  /** Which node inputs each parameter controls, e.g. `{ steps: "30.steps", seed: ["11.seed", "30.seed"] }`. */
  param_mapping?: Record<string, unknown>;
}

export interface StudioWorkflowResponse {
  id: string;
  slug: string;
  name: string;
  category: string;
  engine_family: string;
  description: string;
  workflow_json: Record<string, unknown>;
  default_params: Record<string, unknown>;
  lora_slots: StudioLoraSlot[];
  tags: string[];
  is_builtin: boolean;
  /** Where the runnable node graph comes from on a real ComfyUI. */
  graph_source?: 'api' | 'editor' | 'comfy_template' | 'none';
  comfy_templates?: string[];
  /** `{ param: ["<node_id>.<input>"] }`: when present, a task writes exactly these node inputs. */
  param_mapping?: Record<string, string[]>;
  /** Model files the stored graph loads, with the ComfyUI models/ sub-folder each belongs in. */
  required_models?: { folder: string; name: string }[];
  preparation?: {
    size_step?: number;
    plugins?: string[];
    extra_plugins?: string[];
    gated_repos?: string[];
    precision_pair?: boolean;
    t4_candidate?: boolean;
    verified_on?: string[];
    verified_chains?: string[];
  };
  created_at: string;
  updated_at: string;
}

export interface StudioTaskCreateRequest {
  workflow_slug: string;
  project_id?: string | null;
  project_name?: string | null;
  runtime_id?: string | null;
  account_id?: string | null;
  title?: string;
  prompt?: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  cfg?: number;
  shift?: number;
  sampler?: string;
  scheduler?: string;
  seed?: number;
  frames?: number;
  fps?: number;
  rife_fps?: number;
  crf?: number;
  denoise?: number;
  grow_mask_by?: number;
  seedvr2_preset?: string;
  moss_variant?: string;
  /** MiniMax H3 continuation: closing frames of the previous clip that guide the new one (17k+5). */
  guide_tail_frames?: number;
  reference_asset_ids?: string[];
  mask_asset_id?: string | null;
  loras?: StudioLoraSlot[];
  node_overrides?: Record<string, unknown>;
  auto_dispatch?: boolean;
  auto_precision?: boolean;
  media?: Record<string, string>;
  start_sec?: number;
  duration_sec?: number;
  scale_by?: number;
  bpm?: number;
  multiplier?: number;
  lyrics?: string;
  mask_prompt?: string;
  tracks?: { x: number; y: number }[][];
  postprocess?: string[];
  segment_sec?: number;
}

export interface StudioTaskResponse {
  id: string;
  project_id: string | null;
  project_name: string;
  account_id: string;
  runtime_id: string | null;
  workflow_slug: string;
  workflow_name: string;
  title: string;
  status: string;
  prompt: string;
  negative_prompt: string;
  dispatch_when_ready: boolean;
  params_snapshot: Record<string, unknown>;
  alignment_notes: string[];
  remote_prompt_id: string;
  progress_pct: number;
  stage_timings: Record<string, unknown>;
  error_message: string;
  asset_ids: string[];
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface GalleryAssetResponse {
  id: string;
  project_id: string | null;
  project_name: string;
  task_id: string | null;
  runtime_id: string;
  account_name: string;
  workflow_slug: string;
  workflow_name: string;
  kind: string;
  filename: string;
  media_url: string;
  remote_url: string;
  mime_type: string;
  width: number | null;
  height: number | null;
  duration_sec: number | null;
  file_size_bytes: number;
  prompt: string;
  negative_prompt: string;
  params: Record<string, unknown>;
  tags: string[];
  is_favorite: boolean;
  created_at: string;
}

export interface ParsedPromptShot {
  index: number;
  title: string;
  prompt: string;
  negative_prompt: string;
  width: number | null;
  height: number | null;
  steps: number | null;
  cfg: number | null;
  shift: number | null;
  seed: number | null;
  sampler: string | null;
  scheduler: string | null;
  frames: number | null;
  loras: StudioLoraSlot[];
}

export interface PromptParseResponse {
  shots: ParsedPromptShot[];
  warnings: string[];
}
