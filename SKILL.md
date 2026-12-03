---
name: colab-web-control
description: Control multi-account Google Colab GPU notebooks (ComfyUI PRO 6000, vLLM H100, llama.cpp GGUF), run semantic notebook actions or ad-hoc remote Python, manage Google Drive OAuth handoffs, and submit/poll ComfyUI video workflows via Colab Web's built-in MCP Server or REST API.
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
   * Call `colab_list_notebooks` to see available `.ipynb` templates, default GPU (`G4` / `H100`), Drive requirements, and semantic `actions`.
   * Call `colab_get_notebook_schema(notebook_id, param_filter=...)` to inspect exact `#@param` names and choices before overriding them.
2. **Launch GPU Machine**:
   * Call `colab_launch_notebook(account="<name_or_id>", notebook_id="...", gpu_type="G4"|"H100", params={...}, subdomain="...", wait_seconds=15)`.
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
   * For one-off inspection or custom scripts, call `colab_exec_code(runtime_id, code)` or `colab_exec_cells(runtime_id, cells=[...])`.
5. **End-to-End ComfyUI & Creative Studio Generation**:
   * For direct live ComfyUI graph execution: `comfyui_list_workflows`, `comfyui_queue_workflow`, `comfyui_get_result`, `comfyui_interrupt`.
   * For Creative Studio snapshot queues, engine constraint alignment (MiniMax H3 32px / `5+17k`, MOSS Base/SFT, SeedVR2 `4k+1`), and offline gallery management:
     * `studio_list_workflows` / `studio_list_projects` / `studio_list_gallery` (works with 0 GPUs running!)
     * `studio_parse_prompts(raw_text)` to split raw Markdown storyboards or WebUI param dumps into structured shots.
     * `studio_submit_task(workflow_slug, prompt, project_name, width, height, frames, moss_variant, seedvr2_preset)` to create an immutable snapshot task and archive outputs into the gallery.
   * For OpenAI SDK clients: `POST /gateway/v1/images/generations` with a Conversation Virtual API Key (`cw_...`).
6. **Always Tear Down to Save Compute Units (CU)**:
   * When the user's batch job is finished and outputs are saved, call `colab_stop_runtime(runtime_id)` so the GPU stops billing CU and cleans up temporary Cloudflare tunnels.
