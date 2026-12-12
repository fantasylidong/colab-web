---
name: colab-web-control
description: Control multi-account Google Colab GPU notebooks (ComfyUI PRO 6000, vLLM H100, llama.cpp GGUF, Ollama, Speaches speech, Infinity embeddings/rerank, Xinference, or any GitHub app via the Universal launcher), run semantic notebook actions or ad-hoc remote Python, manage Google Drive OAuth handoffs, and submit/poll ComfyUI video workflows via Colab Web's built-in MCP Server or REST API.
---

# Colab Web AI Agent Control Skill

Use this skill when orchestrating remote Google Colab GPU instances managed by **Colab Web** (`colab-web`).

## 1. Connection & Authentication

Obtain an **Agent Control Key** (`cwa_...`) from the Colab Web UI (`密钥与配置库 -> AI / MCP 接入`).

* **Preferred (MCP Streamable HTTP)**: Connect your agent to `<BASE_URL>/mcp` with header:
  ```text
  Authorization: Bearer cwa_...
  ```
* **Fallback (REST API)**: Send the same `Authorization: Bearer cwa_...` (or `X-Agent-Key: cwa_...`) header to `<BASE_URL>/api/agent/*`.

## 2. Standard Multi-Account GPU Workflow

1. **Inspect Accounts & Notebooks**:
   * Call `colab_list_accounts` to choose an account with available CU budget and low active usage.
   * Call `colab_list_notebooks` to see available `.ipynb` templates, their `capabilities` (`chat` / `vision` / `embeddings` / `rerank` / `stt` / `tts` / `image` / `video`), default GPU, Drive requirements, and semantic `actions`. Pick the notebook by capability: speech -> `Speaches_Audio_Station`, embeddings/rerank -> `Infinity_Embedding_Rerank_Station`, many models or modalities at once -> `Ollama_Multimodal_Station` / `Xinference_AllInOne_Station`, anything else with an HTTP API -> `Universal_App_Launcher` (params `GIT_REPO_URL`, `SETUP_COMMANDS`, `START_COMMAND`, `PORT`).
   * Call `colab_get_notebook_schema(notebook_id, param_filter=...)` to inspect exact `#@param` names and choices before overriding them.
2. **Launch GPU Machine**:
   * Call `colab_launch_notebook(account="<name_or_id>", notebook_id="...", gpu_type="G4"|"H100", params={...}, subdomain="...", wait_seconds=15)`.
   * For a busy GPU, set `auto_retry_on_busy=true`, a bounded `max_queue_minutes`, and `wait_seconds=0`. Keep the returned runtime ID; do **not** launch again. Attach a background event listener (e.g. an agent host's line monitor) to the returned `milestones_path`. No per-retry AI turns are needed. With the existing base URL and a read-scoped Agent Control Key in the environment:

     ```bash
     python backend/watch_runtime.py "$RUNTIME_ID" --base-url "$BASE_URL" --until running
     ```

     `allocated` means a VM was acquired, **not** that inference is ready. On `running`, send the gateway request; on `waiting_drive_auth`, handle consent then reattach. On `error`, `stopping`, `stopped`, or `deleted`, stop waiting. A disconnected listener must reconnect to the **same** path; current milestones replay, so deduplicate by `(runtime_id, event)`. The listener alone never launches or prolongs a VM. The agent host must deliver stdout/exit as a wake-up event; an MCP HTTP request alone cannot wake a closed client.
   * Saved global Vault keys (e.g. `HF_TOKEN`) are injected automatically—do not ask the user to re-paste them unless missing.
3. **Handle Google Drive OAuth Pause (if `status == "waiting_drive_auth"`)**:
   * Call `colab_get_runtime_status(runtime_id)` to retrieve `drive_auth_url`.
   * Present `drive_auth_url` to the user and ask them to paste back the authorization code.
   * Call `colab_submit_drive_code(runtime_id, code)` to resume automatically.
4. **Operate Running Notebooks Without Full Restart**:
   * Prefer semantic actions via `colab_exec_action(runtime_id, action, params)`:
     * ComfyUI: `download_custom_lora`, `save_plugin_snapshot`, `inspect_drive_storage`, `cleanup_local_cache`, `restart_comfyui`
     * vLLM: `switch_model`, `benchmark_speed`, `launch_gradio_ui`, `inspect_status`, `stop_vllm_service`
     * LlamaCPP: `switch_model`, `benchmark_speed`, `inspect_status`, `stop_llama_server`
     * Ollama: `pull_models`, `benchmark_speed`, `inspect_status`, `view_logs`, `restart_service`, `stop_service`
     * Speaches: `download_models`, `roundtrip_test`, `inspect_status`, `view_logs`, `restart_service`, `stop_service`
     * Infinity: `switch_models`, `api_selftest`, `inspect_status`, `view_logs`, `stop_service`
     * Xinference: `launch_models`, `api_selftest`, `inspect_status`, `view_logs`, `stop_service`
     * Universal launcher: `restart_app`, `update_code`, `inspect_status`, `view_logs`, `stop_app`
   * Never set `API_KEY` or `PORT` params unless the user asks: the control plane fills them so the gateway and the notebook agree.
   * For one-off inspection or custom scripts, call `colab_exec_code(runtime_id, code)` or `colab_exec_cells(runtime_id, cells=[...])`.
5. **End-to-End ComfyUI & Creative Studio Generation**:
   * For direct live ComfyUI graph execution: `comfyui_list_workflows`, `comfyui_queue_workflow`, `comfyui_get_result`, `comfyui_interrupt`.
   * For Creative Studio snapshot queues, engine constraint alignment (MiniMax H3 32px / `5+17k`, MOSS Base/SFT, SeedVR2 `4k+1`), and offline gallery management:
     * `studio_list_workflows` / `studio_list_projects` / `studio_list_gallery` (works with 0 GPUs running!)
     * `studio_parse_prompts(raw_text)` to split raw Markdown storyboards or WebUI param dumps into structured shots.
     * `studio_submit_task(workflow_slug, prompt, project_name, width, height, frames, moss_variant, seedvr2_preset)` to create an immutable snapshot task and archive outputs into the gallery.
   * For OpenAI SDK clients: `POST /gateway/v1/images/generations` with a Conversation Virtual API Key (`cw_...`).
   * Built-in Studio workflows come in two kinds (`studio_list_workflows` shows `graph_source` for each). Engine presets (`comfy_template`) store parameters only and run the engine's workflow file saved on the ComfyUI machine. The 31 workflows tagged `Drawing Studio` (`api`) ship a complete node graph plus a parameter mapping: only the parameters in `mapped_params` take effect, everything else needs `node_overrides`, and `required_models` lists the model files the graph loads. Workflows with `graph_source == "none"` need a workflow JSON imported first (`PUT /api/studio/workflows/{id}/graph`, editor or API format).
   * MiniMax H3 workflows take `reference_asset_ids` in order: reference images (up to 9), keyframes (1 = first frame, 2 = first + last, 3+ spread over the timeline), or for `h3-fl2va-continue-*` the previous clip (a video asset) plus optional target images; `guide_tail_frames` (5, 22, 39) sets the overlap.
   * `comfyui_queue_workflow` also accepts workflows saved from the ComfyUI editor (by `workflow_name` or inline): they are converted to API format automatically. Nodes inside subgraphs are addressed as `<instance>:<node>` in `node_overrides`.
   * Prompt, seed, size and frame count are applied by role; step counts driven by a workflow's own switches are left alone. If a task fails, read `error_message`: it names the ComfyUI node and reason.
6. **Multimodal OpenAI-Compatible Gateway (Conversation Virtual API Key `cw_...`, base `<BASE_URL>/gateway/v1`)**:
   * Chat: `chat/completions`, `messages` (Anthropic), `responses`, `completions` — all honour `"stream": true`.
   * Retrieval: `embeddings`, `rerank`. Speech: `audio/speech`, `audio/transcriptions`, `audio/translations`.
   * Media: `images/generations`, and asynchronous video via `POST videos` -> poll `GET videos/{id}` until `status == "completed"` -> `GET videos/{id}/content`.
   * `GET models` returns `x_colab_capabilities`: only call routes the bound notebook supports. Any other upstream path is reachable through `<BASE_URL>/gateway/proxy/<session_name>/<path>`.
7. **Always Tear Down to Save Compute Units (CU)**:
   * When the user's batch job is finished and outputs are saved, call `colab_stop_runtime(runtime_id)` so the GPU stops billing CU and cleans up temporary Cloudflare tunnels.
