import type {
  AccountImportADCRequest,
  AccountResponse,
  AccountUpdateRequest,
  AccountUsageResponse,
  AccountVerifyResponse,
  AdminLoginRequest,
  AdminSetupRequest,
  AgentApiKeyCreateRequest,
  AgentApiKeyResponse,
  AgentApiKeyRevealResponse,
  AuthMeResponse,
  AuthStatusResponse,
  BackupExportRequest,
  BackupExportResponse,
  BackupImportRequest,
  BackupImportResponse,
  CloudflareConfigResponse,
  CloudflareConfigUpdateRequest,
  CloudflareTestResponse,
  ComfyJobResultResponse,
  ComfyQueueStatusResponse,
  ComfyQueueWorkflowRequest,
  ComfyQueueWorkflowResponse,
  ComfyWorkflowInfo,
  ConversationChatRequest,
  ConversationChatResponse,
  ConversationCreateRequest,
  ConversationMessageResponse,
  ConversationResponse,
  ConversationSpeechOptionsResponse,
  ConversationSpeechRequest,
  ConversationUpdateRequest,
  DriveAuthCodeRequest,
  EnvSnippetRequest,
  EnvSnippetResponse,
  GalleryAssetResponse,
  HealthResponse,
  McpToolsListResponse,
  NotebookInfo,
  NotebookLastConfigResponse,
  OAuthCompleteRequest,
  OAuthStartRequest,
  OAuthStartResponse,
  PresetCreateRequest,
  PresetResponse,
  PromptParseResponse,
  RuntimeEventItem,
  RuntimeExecResponse,
  RuntimeLaunchRequest,
  RuntimeLogsResponse,
  RuntimeMetricsResponse,
  RuntimeResponse,
  SavedSecretCreateRequest,
  SavedSecretResponse,
  SavedSecretRevealResponse,
  SavedSecretUpdateRequest,
  SpeechClipResponse,
  StudioProjectCreateRequest,
  StudioProjectResponse,
  StudioTaskCreateRequest,
  StudioTaskResponse,
  StudioWorkflowCreateRequest,
  StudioWorkflowResponse,
  TokenResponse,
  TunnelCreateRequest,
  TunnelRecordResponse,
  VirtualApiKeyCreateRequest,
  VirtualApiKeyResponse,
  VirtualApiKeyRevealResponse,
} from '../types/api';

const TOKEN_STORAGE_KEY = 'colab_web_jwt';

type UnauthorizedListener = () => void;
const unauthorizedListeners = new Set<UnauthorizedListener>();

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string): void {
  try {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } catch {
    // ignore storage quota errors
  }
}

export function clearToken(): void {
  try {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function onUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

function notifyUnauthorized(): void {
  clearToken();
  unauthorizedListeners.forEach((fn) => fn());
}

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function extractErrorMessage(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== 'object') {
    return fallback;
  }
  const data = payload as Record<string, unknown>;
  const detail = data.detail ?? data.message ?? data.error;
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    return detail
      .map((item) => {
        if (typeof item === 'string') return item;
        if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          const loc = Array.isArray(obj.loc) ? obj.loc.slice(1).join('.') : '';
          const msg = typeof obj.msg === 'string' ? obj.msg : JSON.stringify(obj);
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(item);
      })
      .join('；');
  }
  return fallback;
}

interface RequestOptions extends RequestInit {
  skipAuth?: boolean;
  suppressUnauthorizedEvent?: boolean;
}

async function send(path: string, options: RequestOptions): Promise<Response> {
  const { skipAuth = false, suppressUnauthorizedEvent: _suppress, headers, body, ...rest } = options;
  const reqHeaders = new Headers(headers);

  if (!skipAuth) {
    const token = getToken();
    if (token) {
      reqHeaders.set('Authorization', `Bearer ${token}`);
    }
  }

  const isFormData = typeof FormData !== 'undefined' && body instanceof FormData;
  if (!isFormData && body !== undefined && !reqHeaders.has('Content-Type')) {
    reqHeaders.set('Content-Type', 'application/json');
  }

  return fetch(path, { ...rest, headers: reqHeaders, body });
}

function parseBody(text: string): unknown {
  if (!text) return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function toApiError(response: Response, parsed: unknown, suppressUnauthorizedEvent: boolean): ApiError {
  if (response.status === 401 && !suppressUnauthorizedEvent) {
    notifyUnauthorized();
  }
  const message = extractErrorMessage(
    parsed,
    typeof parsed === 'string' && parsed.trim()
      ? parsed.slice(0, 200)
      : `请求失败 (HTTP ${response.status})`
  );
  return new ApiError(message, response.status, parsed);
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await send(path, options);
  const parsed = parseBody(await response.text());
  if (!response.ok) {
    throw toApiError(response, parsed, options.suppressUnauthorizedEvent ?? false);
  }
  return parsed as T;
}

/** Like `request`, for endpoints that answer with a file (audio, images...) instead of JSON. */
async function requestBlob(
  path: string,
  options: RequestOptions = {}
): Promise<{ blob: Blob; headers: Headers }> {
  const response = await send(path, options);
  if (!response.ok) {
    const parsed = parseBody(await response.text());
    throw toApiError(response, parsed, options.suppressUnauthorizedEvent ?? false);
  }
  return { blob: await response.blob(), headers: response.headers };
}

export function buildLogsWebSocketUrl(runtimeId: string): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const token = getToken() ?? '';
  const query = token ? `?token=${encodeURIComponent(token)}` : '';
  return `${protocol}//${window.location.host}/api/runtimes/${encodeURIComponent(runtimeId)}/logs/ws${query}`;
}

export function buildGalleryMediaUrl(assetId: string): string {
  const token = getToken() ?? '';
  const query = token ? `?token=${encodeURIComponent(token)}` : '';
  return `/api/studio/gallery/${encodeURIComponent(assetId)}/media${query}`;
}

/** URL an <audio> element or download link can load directly (carries the admin token). */
export function buildSpeechAudioUrl(clipId: string, download = false): string {
  const params = new URLSearchParams();
  const token = getToken();
  if (token) params.set('token', token);
  if (download) params.set('download', 'true');
  const query = params.toString();
  return `/api/speech/clips/${encodeURIComponent(clipId)}/audio${query ? `?${query}` : ''}`;
}

export const api = {
  // Health
  health: () => request<HealthResponse>('/api/health', { skipAuth: true }),

  // Auth
  authStatus: () =>
    request<AuthStatusResponse>('/api/auth/status', { suppressUnauthorizedEvent: true }),
  authSetup: (data: AdminSetupRequest) =>
    request<TokenResponse>('/api/auth/setup', {
      method: 'POST',
      body: JSON.stringify(data),
      skipAuth: true,
      suppressUnauthorizedEvent: true,
    }),
  authLogin: (data: AdminLoginRequest) =>
    request<TokenResponse>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify(data),
      skipAuth: true,
      suppressUnauthorizedEvent: true,
    }),
  authMe: () => request<AuthMeResponse>('/api/auth/me'),

  // Accounts
  listAccounts: () => request<AccountResponse[]>('/api/accounts'),
  startAccountOAuth: (data: OAuthStartRequest) =>
    request<OAuthStartResponse>('/api/accounts/oauth/start', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  completeAccountOAuth: (data: OAuthCompleteRequest) =>
    request<AccountResponse>('/api/accounts/oauth/complete', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  importAccountADC: (data: AccountImportADCRequest) =>
    request<AccountResponse>('/api/accounts/import-adc', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateAccount: (id: string, data: AccountUpdateRequest) =>
    request<AccountResponse>(`/api/accounts/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  getAccountUsage: (id: string) =>
    request<AccountUsageResponse>(`/api/accounts/${encodeURIComponent(id)}/usage`, { cache: 'no-store' }),
  verifyAccount: (id: string) =>
    request<AccountVerifyResponse>(`/api/accounts/${encodeURIComponent(id)}/verify`, {
      method: 'POST',
    }),
  deleteAccount: (id: string) =>
    request<unknown>(`/api/accounts/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  // Notebooks & Presets
  listNotebooks: () => request<NotebookInfo[]>('/api/notebooks'),
  getNotebook: (id: string) => request<NotebookInfo>(`/api/notebooks/${encodeURIComponent(id)}`),
  uploadNotebook: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return request<NotebookInfo>('/api/notebooks/upload', {
      method: 'POST',
      body: formData,
    });
  },
  listPresets: () => request<PresetResponse[]>('/api/presets'),
  createPreset: (data: PresetCreateRequest) =>
    request<PresetResponse>('/api/presets', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deletePreset: (id: string) =>
    request<unknown>(`/api/presets/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  // Runtimes
  listRuntimes: () => request<RuntimeResponse[]>('/api/runtimes'),
  launchRuntime: (data: RuntimeLaunchRequest) =>
    request<RuntimeResponse>('/api/runtimes/launch', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getRuntime: (id: string) => request<RuntimeResponse>(`/api/runtimes/${encodeURIComponent(id)}`),
  stopRuntime: (id: string) =>
    request<RuntimeResponse>(`/api/runtimes/${encodeURIComponent(id)}/stop`, {
      method: 'POST',
    }),
  cancelRuntimeQueue: (id: string) =>
    request<RuntimeResponse>(`/api/runtimes/${encodeURIComponent(id)}/cancel-queue`, {
      method: 'POST',
    }),
  deleteRuntime: (id: string) =>
    request<unknown>(`/api/runtimes/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  submitDriveMountCode: (id: string, data: DriveAuthCodeRequest) =>
    request<RuntimeResponse>(`/api/runtimes/${encodeURIComponent(id)}/drivemount-code`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getRuntimeLogs: (id: string) =>
    request<RuntimeLogsResponse>(`/api/runtimes/${encodeURIComponent(id)}/logs`),
  getRuntimeMetrics: (id: string) =>
    request<RuntimeMetricsResponse>(`/api/runtimes/${encodeURIComponent(id)}/metrics`),

  // Conversations & Virtual API Keys
  listConversations: () => request<ConversationResponse[]>('/api/conversations'),
  createConversation: (data: ConversationCreateRequest) =>
    request<ConversationResponse>('/api/conversations', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getConversation: (id: string) =>
    request<ConversationResponse>(`/api/conversations/${encodeURIComponent(id)}`),
  updateConversation: (id: string, data: ConversationUpdateRequest) =>
    request<ConversationResponse>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  deleteConversation: (id: string) =>
    request<unknown>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  startConversationRuntime: (id: string) =>
    request<RuntimeResponse | ConversationResponse>(
      `/api/conversations/${encodeURIComponent(id)}/start`,
      { method: 'POST' }
    ),
  stopConversationRuntime: (id: string) =>
    request<RuntimeResponse | ConversationResponse>(
      `/api/conversations/${encodeURIComponent(id)}/stop`,
      { method: 'POST' }
    ),
  listConversationMessages: (id: string) =>
    request<ConversationMessageResponse[]>(
      `/api/conversations/${encodeURIComponent(id)}/messages`
    ),
  sendConversationChat: (id: string, data: ConversationChatRequest) =>
    request<ConversationChatResponse>(`/api/conversations/${encodeURIComponent(id)}/chat`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getConversationSpeechOptions: (id: string) =>
    request<ConversationSpeechOptionsResponse>(
      `/api/conversations/${encodeURIComponent(id)}/speech/options`
    ),
  synthesizeConversationSpeech: (id: string, data: ConversationSpeechRequest) =>
    requestBlob(`/api/conversations/${encodeURIComponent(id)}/speech`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  importSpeechClip: (id: string, project: string) =>
    request<GalleryAssetResponse>(`/api/studio/gallery/speech/${encodeURIComponent(id)}?project_id=${encodeURIComponent(project)}`, { method: 'POST' }),
  listSpeechClips: (limit = 50) => request<SpeechClipResponse[]>(`/api/speech/clips?limit=${limit}`),
  deleteSpeechClip: (id: string) =>
    request<unknown>(`/api/speech/clips/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listConversationApiKeys: (id: string) =>
    request<VirtualApiKeyResponse[]>(`/api/conversations/${encodeURIComponent(id)}/api-keys`),
  createConversationApiKey: (id: string, data: VirtualApiKeyCreateRequest) =>
    request<VirtualApiKeyResponse>(`/api/conversations/${encodeURIComponent(id)}/api-keys`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  revealConversationApiKey: (id: string, keyId: string) =>
    request<VirtualApiKeyRevealResponse>(
      `/api/conversations/${encodeURIComponent(id)}/api-keys/${encodeURIComponent(keyId)}/reveal`,
      { method: 'POST' }
    ),
  deleteConversationApiKey: (id: string, keyId: string) =>
    request<unknown>(
      `/api/conversations/${encodeURIComponent(id)}/api-keys/${encodeURIComponent(keyId)}`,
      { method: 'DELETE' }
    ),

  // Cloudflare
  getCloudflareConfig: () => request<CloudflareConfigResponse>('/api/cloudflare/config'),
  updateCloudflareConfig: (data: CloudflareConfigUpdateRequest) =>
    request<CloudflareConfigResponse>('/api/cloudflare/config', {
      method: 'PUT',
      body: JSON.stringify(data),
    }),
  testCloudflareConfig: () =>
    request<CloudflareTestResponse>('/api/cloudflare/test', {
      method: 'POST',
    }),
  listCloudflareTunnels: () => request<TunnelRecordResponse[]>('/api/cloudflare/tunnels'),
  createCloudflareTunnel: (data: TunnelCreateRequest) =>
    request<TunnelRecordResponse>('/api/cloudflare/tunnels', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteCloudflareTunnel: (id: string) =>
    request<unknown>(`/api/cloudflare/tunnels/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  // Settings Vault, Remembered Configs & Encrypted Backup
  listSavedSecrets: () => request<SavedSecretResponse[]>('/api/settings/secrets'),
  createSavedSecret: (data: SavedSecretCreateRequest) =>
    request<SavedSecretResponse>('/api/settings/secrets', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateSavedSecret: (id: string, data: SavedSecretUpdateRequest) =>
    request<SavedSecretResponse>(`/api/settings/secrets/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  revealSavedSecret: (id: string) =>
    request<SavedSecretRevealResponse>(`/api/settings/secrets/${encodeURIComponent(id)}/reveal`, {
      method: 'POST',
    }),
  deleteSavedSecret: (id: string) =>
    request<unknown>(`/api/settings/secrets/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  listNotebookLastConfigs: () =>
    request<Record<string, NotebookLastConfigResponse>>('/api/settings/notebook-configs'),
  deleteNotebookLastConfig: (notebookId: string) =>
    request<unknown>(`/api/settings/notebook-configs/${encodeURIComponent(notebookId)}`, {
      method: 'DELETE',
    }),
  exportBackup: (data: BackupExportRequest) =>
    request<BackupExportResponse>('/api/settings/backup/export', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  importBackup: (data: BackupImportRequest) =>
    request<BackupImportResponse>('/api/settings/backup/import', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  exportEnvSnippet: (data: EnvSnippetRequest) =>
    request<EnvSnippetResponse>('/api/settings/export-env', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // AI Agent Control Keys, MCP Tools, Remote Exec & ComfyUI Bridge
  listAgentKeys: () => request<AgentApiKeyResponse[]>('/api/agent/keys'),
  createAgentKey: (data: AgentApiKeyCreateRequest) =>
    request<AgentApiKeyResponse>('/api/agent/keys', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  revealAgentKey: (id: string) =>
    request<AgentApiKeyRevealResponse>(`/api/agent/keys/${encodeURIComponent(id)}/reveal`, {
      method: 'POST',
    }),
  deleteAgentKey: (id: string) =>
    request<unknown>(`/api/agent/keys/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  listMcpTools: () => request<McpToolsListResponse>('/api/agent/mcp-tools'),
  execRuntimeCode: (runtimeId: string, code: string) =>
    request<RuntimeExecResponse>(`/api/agent/runtimes/${encodeURIComponent(runtimeId)}/exec-code`, {
      method: 'POST',
      body: JSON.stringify({ code }),
    }),
  execRuntimeAction: (
    runtimeId: string,
    action: string,
    params: Record<string, unknown> = {}
  ) =>
    request<RuntimeExecResponse>(
      `/api/agent/runtimes/${encodeURIComponent(runtimeId)}/exec-action`,
      {
        method: 'POST',
        body: JSON.stringify({ action, params }),
      }
    ),
  listRuntimeEvents: (runtimeId: string) =>
    request<RuntimeEventItem[]>(`/api/agent/runtimes/${encodeURIComponent(runtimeId)}/events`),
  listComfyWorkflows: (runtimeId: string) =>
    request<ComfyWorkflowInfo[]>(
      `/api/agent/runtimes/${encodeURIComponent(runtimeId)}/comfyui/workflows`
    ),
  getComfyQueue: (runtimeId: string) =>
    request<ComfyQueueStatusResponse>(
      `/api/agent/runtimes/${encodeURIComponent(runtimeId)}/comfyui/queue`
    ),
  queueComfyWorkflow: (runtimeId: string, data: ComfyQueueWorkflowRequest) =>
    request<ComfyQueueWorkflowResponse>(
      `/api/agent/runtimes/${encodeURIComponent(runtimeId)}/comfyui/queue`,
      {
        method: 'POST',
        body: JSON.stringify(data),
      }
    ),
  getComfyJobResult: (runtimeId: string, promptId: string) =>
    request<ComfyJobResultResponse>(
      `/api/agent/runtimes/${encodeURIComponent(runtimeId)}/comfyui/history/${encodeURIComponent(promptId)}`
    ),
  interruptComfy: (runtimeId: string) =>
    request<unknown>(`/api/agent/runtimes/${encodeURIComponent(runtimeId)}/comfyui/interrupt`, {
      method: 'POST',
    }),

  // Creative Studio (Projects, Workflows, Prompt Parser, Snapshot Tasks, Offline Gallery)
  listStudioProjects: () => request<StudioProjectResponse[]>('/api/studio/projects'),
  createStudioProject: (data: StudioProjectCreateRequest) =>
    request<StudioProjectResponse>('/api/studio/projects', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteStudioProject: (id: string) =>
    request<unknown>(`/api/studio/projects/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listStudioWorkflows: (category?: string) =>
    request<StudioWorkflowResponse[]>(
      category ? `/api/studio/workflows?category=${encodeURIComponent(category)}` : '/api/studio/workflows'
    ),
  createStudioWorkflow: (data: StudioWorkflowCreateRequest) =>
    request<StudioWorkflowResponse>('/api/studio/workflows', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  replaceStudioWorkflowGraph: (id: string, workflowJson: Record<string, unknown>) =>
    request<StudioWorkflowResponse>(`/api/studio/workflows/${encodeURIComponent(id)}/graph`, {
      method: 'PUT',
      body: JSON.stringify({ workflow_json: workflowJson }),
    }),
  deleteStudioWorkflow: (id: string) =>
    request<unknown>(`/api/studio/workflows/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  parseStudioPrompts: (rawText: string, defaultWorkflowSlug = 'moss-image-sft') =>
    request<PromptParseResponse>('/api/studio/parse-prompts', {
      method: 'POST',
      body: JSON.stringify({ raw_text: rawText, default_workflow_slug: defaultWorkflowSlug }),
    }),
  listStudioTasks: (limit = 60) =>
    request<StudioTaskResponse[]>(`/api/studio/tasks?limit=${limit}`),
  createStudioTask: (data: StudioTaskCreateRequest) =>
    request<StudioTaskResponse>('/api/studio/tasks', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  createStudioTasksBatch: (tasks: StudioTaskCreateRequest[]) =>
    request<StudioTaskResponse[]>('/api/studio/tasks/batch', {
      method: 'POST',
      body: JSON.stringify({ tasks }),
    }),
  dispatchStudioTask: (id: string) =>
    request<StudioTaskResponse>(`/api/studio/tasks/${encodeURIComponent(id)}/dispatch`, {
      method: 'POST',
    }),
  cancelStudioTask: (id: string) =>
    request<StudioTaskResponse>(`/api/studio/tasks/${encodeURIComponent(id)}/cancel`, {
      method: 'POST',
    }),
  deleteStudioTask: (id: string) =>
    request<unknown>(`/api/studio/tasks/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listGalleryAssets: (params?: {
    project_id?: string;
    kind?: string;
    favorites_only?: boolean;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.project_id) qs.set('project_id', params.project_id);
    if (params?.kind) qs.set('kind', params.kind);
    if (params?.favorites_only) qs.set('favorites_only', 'true');
    if (params?.search) qs.set('search', params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request<GalleryAssetResponse[]>(`/api/studio/gallery${suffix}`);
  },
  editGalleryVideo: (clips: { asset_id: string; start_sec: number; duration_sec: number }[], speed: number, projectId?: string) =>
    request<GalleryAssetResponse>('/api/studio/gallery/edit', {
      method: 'POST', body: JSON.stringify({ clips, speed, project_id: projectId }),
    }),
  uploadGalleryAsset: (file: File, opts?: { project_id?: string; kind?: string; prompt?: string }) => {
    const fd = new FormData();
    fd.append('file', file);
    if (opts?.project_id) fd.append('project_id', opts.project_id);
    if (opts?.kind) fd.append('kind', opts.kind);
    if (opts?.prompt) fd.append('prompt', opts.prompt);
    return request<GalleryAssetResponse>('/api/studio/gallery/upload', {
      method: 'POST',
      body: fd,
    });
  },
  updateGalleryAsset: (
    id: string,
    data: { project_id?: string | null; is_favorite?: boolean; tags?: string[] }
  ) =>
    request<GalleryAssetResponse>(`/api/studio/gallery/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  bulkMoveGalleryAssets: (assetIds: string[], projectId: string | null) =>
    request<{ moved: number }>('/api/studio/gallery/bulk-move', {
      method: 'POST',
      body: JSON.stringify({ asset_ids: assetIds, project_id: projectId }),
    }),
  downloadGalleryZip: async (assetIds: string[], includeMetadataJson = true): Promise<Blob> => {
    const token = getToken();
    const res = await fetch('/api/studio/gallery/zip', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({
        asset_ids: assetIds,
        include_metadata_json: includeMetadataJson,
      }),
    });
    if (!res.ok) throw new Error(`打包下载失败 (HTTP ${res.status})`);
    return res.blob();
  },
  deleteGalleryAsset: (id: string) =>
    request<unknown>(`/api/studio/gallery/${encodeURIComponent(id)}`, { method: 'DELETE' }),
};
