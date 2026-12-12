from __future__ import annotations

import json
import secrets
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import AgentAuthContext, bearer_scheme, resolve_agent_or_admin
from ..models import (
    ColabAccount,
    Conversation,
    ConversationMessage,
    GalleryAsset,
    NotebookPreset,
    RuntimeInstance,
    StudioProject,
    StudioTask,
    StudioWorkflow,
)
from ..schemas import ComfyQueueWorkflowRequest, RuntimeLaunchRequest, StudioTaskCreateRequest
from ..services.comfyui_service import comfyui_service
from ..services.gateway_service import gateway_service
from ..services.notebook_engine import notebook_engine
from ..services.orchestrator import orchestrator
from ..services.studio_service import parse_mixed_prompts, studio_service

router = APIRouter(tags=["mcp"])

MCP_PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "colab-web-mcp", "version": "0.2.0"}

# Declarative catalog of all 19 MCP tools + required Agent scope
MCP_TOOLS_CATALOG: List[Dict[str, Any]] = [
    {
        "name": "colab_list_accounts",
        "scope": "read",
        "description": "List all logged-in Google Colab accounts with tier, CU budget/usage, and active runtime count.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_list_notebooks",
        "scope": "read",
        "description": "List all discovered .ipynb notebooks with default GPU, port, service type, Drive requirement, and available semantic actions.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_get_notebook_schema",
        "scope": "read",
        "description": "Inspect a notebook's parsed #@param form schema and semantic actions. Optional keyword filter trims large notebooks.",
        "inputSchema": {
            "type": "object",
            "required": ["notebook_id"],
            "properties": {
                "notebook_id": {"type": "string", "description": "Notebook ID or filename (e.g. ComfyUI_PRO6000_Video_Studio)"},
                "param_filter": {"type": "string", "description": "Optional case-insensitive substring filter for parameter names/descriptions"},
            },
        },
    },
    {
        "name": "colab_list_presets",
        "scope": "read",
        "description": "List saved reusable Notebook Presets (preconfigured GPU, Drive, params, and encrypted secrets).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_list_runtimes",
        "scope": "read",
        "description": "List active and historical Colab GPU runtimes with status, account, fixed Cloudflare URL, and CU burn.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "active_only": {"type": "boolean", "default": False, "description": "Return only non-stopped runtimes"}
            },
        },
    },
    {
        "name": "colab_launch_notebook",
        "scope": "control",
        "description": "Provision a Colab GPU VM on a specified account (by ID or name) and execute a notebook/preset with #@param overrides and auto-injected Vault secrets.",
        "inputSchema": {
            "type": "object",
            "required": ["account", "notebook_id"],
            "properties": {
                "account": {"type": "string", "description": "Colab account ID or account name"},
                "notebook_id": {"type": "string", "description": "Notebook ID or filename"},
                "preset_id": {"type": "string", "description": "Optional saved Preset ID"},
                "gpu_type": {"type": "string", "description": "GPU accelerator: H100, G4, A100, L4, T4, CPU"},
                "high_mem": {"type": "boolean", "default": True},
                "mount_drive": {"type": "boolean", "description": "Whether to mount Google Drive (may pause for user Drive OAuth code)"},
                "subdomain": {"type": "string", "description": "Optional Cloudflare fixed subdomain prefix"},
                "cf_mode": {"type": "string", "enum": ["none", "direct_tunnel", "control_plane_proxy"]},
                "idle_timeout_minutes": {"type": "integer", "default": 25},
                "params": {"type": "object", "description": "Dictionary of #@param overrides"},
                "auto_retry_on_busy": {"type": "boolean", "default": False, "description": "Keep requesting this GPU in the background until allocated or the queue deadline expires"},
                "retry_interval_seconds": {"type": "integer", "minimum": 1, "maximum": 300, "default": 15},
                "max_queue_minutes": {"type": "integer", "minimum": 1, "maximum": 360, "default": 30},
                "wait_seconds": {"type": "number", "default": 0, "description": "Use 0 to return immediately, then subscribe to the returned milestones_path for allocation and readiness"},
            },
        },
    },
    {
        "name": "colab_get_runtime_status",
        "scope": "read",
        "description": "Get detailed runtime status, public/local URLs, drive_auth_url (if waiting for Drive consent), optional GPU metrics, and structured @@COLAB_WEB_EVENT records.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id"],
            "properties": {
                "runtime_id": {"type": "string"},
                "include_metrics": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "colab_get_runtime_logs",
        "scope": "read",
        "description": "Fetch the latest N lines of stdout/stderr logs from a Colab runtime.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id"],
            "properties": {
                "runtime_id": {"type": "string"},
                "tail": {"type": "integer", "default": 60, "minimum": 1, "maximum": 500},
            },
        },
    },
    {
        "name": "colab_submit_drive_code",
        "scope": "control",
        "description": "Submit the Google Drive OAuth verification code obtained from the user to resume a runtime in waiting_drive_auth state.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id", "code"],
            "properties": {
                "runtime_id": {"type": "string"},
                "code": {"type": "string", "description": "Authorization code pasted by the user"},
            },
        },
    },
    {
        "name": "colab_exec_action",
        "scope": "control",
        "description": "Execute a named semantic action from manifests.yaml (e.g. download_custom_lora, save_plugin_snapshot, switch_model, benchmark_speed) on a running runtime without reprovisioning.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id", "action"],
            "properties": {
                "runtime_id": {"type": "string"},
                "action": {"type": "string", "description": "Action name from colab_get_notebook_schema"},
                "params": {"type": "object", "description": "Optional #@param overrides for the action"},
            },
        },
    },
    {
        "name": "colab_exec_cells",
        "scope": "exec",
        "description": "Execute specific cell index(es) of a running runtime's notebook with optional #@param overrides.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id", "cells"],
            "properties": {
                "runtime_id": {"type": "string"},
                "cells": {"type": "array", "items": {"type": "integer"}},
                "params": {"type": "object"},
            },
        },
    },
    {
        "name": "colab_exec_code",
        "scope": "exec",
        "description": "Run ad-hoc Python / IPython code directly inside a running Colab VM session.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id", "code"],
            "properties": {
                "runtime_id": {"type": "string"},
                "code": {"type": "string", "description": "Python code to run on the remote Colab kernel"},
            },
        },
    },
    {
        "name": "colab_stop_runtime",
        "scope": "control",
        "description": "Gracefully stop a Colab runtime, clean up its Cloudflare tunnel/DNS, and settle CU usage.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id"],
            "properties": {"runtime_id": {"type": "string"}},
        },
    },
    {
        "name": "colab_list_conversations",
        "scope": "read",
        "description": "List conversations and which Colab account, notebook, and Auto-Wake policy each conversation is bound to.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_chat_conversation",
        "scope": "control",
        "description": "Send a message inside a conversation (auto-waking its bound Colab account's GPU if stopped and auto_wake=true).",
        "inputSchema": {
            "type": "object",
            "required": ["conversation_id", "message"],
            "properties": {
                "conversation_id": {"type": "string"},
                "message": {"type": "string"},
                "temperature": {"type": "number", "default": 0.7},
                "max_tokens": {"type": "integer", "default": 2048},
            },
        },
    },
    {
        "name": "comfyui_list_workflows",
        "scope": "comfyui",
        "description": "List synced ComfyUI workflows plus live queue & VRAM status on a running ComfyUI runtime.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id"],
            "properties": {"runtime_id": {"type": "string"}},
        },
    },
    {
        "name": "comfyui_queue_workflow",
        "scope": "comfyui",
        "description": "Patch prompts, seed, steps, dimensions, frames, or node dot-path overrides into a ComfyUI workflow and submit it to /prompt.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id"],
            "properties": {
                "runtime_id": {"type": "string"},
                "workflow_name": {"type": "string", "description": "Synced workflow JSON filename (e.g. 08_MiniMaxH3_T2V_AudioVideo.json)"},
                "workflow_json": {"type": "object", "description": "Optional inline ComfyUI API-format prompt graph"},
                "positive_prompt": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "seed": {"type": "integer"},
                "steps": {"type": "integer"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "frames": {"type": "integer"},
                "node_overrides": {"type": "object", "description": "Explicit node overrides like {'6.inputs.text': '...'}"},
            },
        },
    },
    {
        "name": "comfyui_get_result",
        "scope": "comfyui",
        "description": "Poll a submitted ComfyUI prompt_id from /history and return generated video/image output URLs.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id", "prompt_id"],
            "properties": {
                "runtime_id": {"type": "string"},
                "prompt_id": {"type": "string"},
                "wait_seconds": {"type": "number", "default": 0, "description": "Optional long-poll duration (0-120s)"},
            },
        },
    },
    {
        "name": "comfyui_interrupt",
        "scope": "comfyui",
        "description": "Interrupt/cancel the currently executing ComfyUI generation on a runtime.",
        "inputSchema": {
            "type": "object",
            "required": ["runtime_id"],
            "properties": {"runtime_id": {"type": "string"}},
        },
    },
    {
        "name": "studio_list_projects",
        "scope": "read",
        "description": "List offline Creative Studio project folders and their archived asset counts (works even when all GPUs are off).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "studio_list_workflows",
        "scope": "read",
        "description": (
            "List built-in and imported Studio workflows (MiniMax H3, Wan 2.2, LTX-2.5, Hunyuan 1.5, MOSS, Anima, "
            "Illustrious, SDXL Inpaint, SeedVR2). Each entry says where its runnable graph comes from (graph_source), "
            "its default parameters, the parameters it accepts (mapped_params, when the workflow ships its own graph) "
            "and the model files that graph loads (required_models)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Optional filter: video, image, upscale, inpaint, custom"}
            },
        },
    },
    {
        "name": "studio_parse_prompts",
        "scope": "read",
        "description": "Parse raw Markdown storyboards, tables, or WebUI parameter blocks into structured shot prompts ready for batch submission.",
        "inputSchema": {
            "type": "object",
            "required": ["raw_text"],
            "properties": {"raw_text": {"type": "string"}},
        },
    },
    {
        "name": "studio_submit_task",
        "scope": "comfyui",
        "description": "Create an immutable submit-as-snapshot generation task with automatic H3/MOSS/SeedVR2 parameter alignment and auto-archiving into the Studio Gallery.",
        "inputSchema": {
            "type": "object",
            "required": ["workflow_slug", "prompt"],
            "properties": {
                "workflow_slug": {"type": "string"},
                "prompt": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "project_name": {"type": "string"},
                "account": {"type": "string", "description": "Optional Colab account ID or name"},
                "runtime_id": {"type": "string"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "steps": {"type": "integer"},
                "cfg": {"type": "number"},
                "shift": {"type": "number"},
                "seed": {"type": "integer"},
                "frames": {"type": "integer"},
                "moss_variant": {"type": "string", "enum": ["base", "sft"]},
                "seedvr2_preset": {"type": "string", "enum": ["full_hd", "balanced", "low_vram"]},
                "reference_asset_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Gallery asset IDs, in order. MiniMax H3: up to 9 reference images, or keyframes "
                        "(1 = first frame, 2 = first + last, 3+ spread along the timeline); a continuation "
                        "workflow takes the previous clip (a video asset), optionally followed by target images."
                    ),
                },
                "guide_tail_frames": {
                    "type": "integer",
                    "description": "H3 continuation: closing frames of the previous clip to carry over (5, 22, 39...).",
                },
                "node_overrides": {
                    "type": "object",
                    "description": "Explicit node inputs, e.g. {\"20.ref_image_size\": \"max\"}.",
                },
            },
        },
    },
    {
        "name": "studio_list_tasks",
        "scope": "read",
        "description": "List Studio snapshot generation tasks with status, progress, alignment notes, and archived gallery asset IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "default": 20}},
        },
    },
    {
        "name": "studio_list_gallery",
        "scope": "read",
        "description": "Browse offline Studio Gallery assets by project, kind, favorite flag, or search keyword without spinning up a GPU.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "kind": {"type": "string"},
                "search": {"type": "string"},
                "limit": {"type": "integer", "default": 30},
            },
        },
    },
]

MCP_TOOL_SCOPE_MAP: Dict[str, str] = {t["name"]: t["scope"] for t in MCP_TOOLS_CATALOG}

MCP_RESOURCES_CATALOG: List[Dict[str, Any]] = [
    {
        "uri": "colab://accounts",
        "name": "Colab Accounts",
        "description": "All logged-in Google Colab accounts and CU quota usage",
        "mimeType": "application/json",
    },
    {
        "uri": "colab://notebooks",
        "name": "Discovered Notebooks",
        "description": "All discovered .ipynb templates, GPU defaults, and semantic actions",
        "mimeType": "application/json",
    },
    {
        "uri": "colab://runtimes",
        "name": "GPU Runtimes",
        "description": "Current and historical Colab GPU runtimes",
        "mimeType": "application/json",
    },
    {
        "uri": "colab://conversations",
        "name": "Bound Conversations",
        "description": "Conversations and their bound Colab accounts",
        "mimeType": "application/json",
    },
    {
        "uri": "colab://gallery",
        "name": "Studio Gallery",
        "description": "Offline Creative Studio gallery assets and metadata",
        "mimeType": "application/json",
    },
]


def _jsonrpc_ok(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


async def _resolve_account_by_id_or_name(db: AsyncSession, account_ref: str) -> ColabAccount:
    ref = account_ref.strip()
    acc = await db.get(ColabAccount, ref)
    if acc is not None:
        return acc
    acc = (
        await db.execute(select(ColabAccount).where(ColabAccount.name == ref))
    ).scalar_one_or_none()
    if acc is None:
        raise ValueError(f"Colab account not found by id or name: '{account_ref}'")
    return acc


async def _dispatch_tool(
    name: str,
    args: Dict[str, Any],
    db: AsyncSession,
) -> Any:
    if name == "colab_list_accounts":
        accs = (await db.execute(select(ColabAccount).order_by(ColabAccount.created_at.desc()))).scalars().all()
        rts = (await db.execute(select(RuntimeInstance))).scalars().all()
        active_by_acc: Dict[str, int] = {}
        for r in rts:
            if r.status not in ("stopped", "error"):
                active_by_acc[r.account_id] = active_by_acc.get(r.account_id, 0) + 1
        return [
            {
                "id": a.id,
                "name": a.name,
                "email": a.email,
                "tier": a.tier,
                "status": a.status,
                "monthly_cu_budget": a.monthly_cu_budget,
                "estimated_cu_used": a.estimated_cu_used,
                "active_runtime_count": active_by_acc.get(a.id, 0),
            }
            for a in accs
        ]

    if name == "colab_list_notebooks":
        return [
            {
                "id": nb.id,
                "filename": nb.filename,
                "title": nb.title,
                "service_type": nb.service_type,
                "capabilities": nb.capabilities,
                "default_gpu": nb.default_gpu,
                "default_port": nb.default_port,
                "requires_drive": nb.requires_drive,
                "param_count": len(nb.params),
                "actions": [
                    {"name": a.name, "label": a.label, "cells": a.cells, "description": a.description}
                    for a in nb.actions
                ],
            }
            for nb in notebook_engine.list_notebooks()
        ]

    if name == "colab_get_notebook_schema":
        nb = notebook_engine.get_notebook(str(args["notebook_id"]))
        flt = str(args.get("param_filter") or "").strip().lower()
        params = nb.params
        if flt:
            params = [
                p
                for p in params
                if flt in p.name.lower()
                or flt in p.description.lower()
                or flt in p.section.lower()
            ]
        return {
            "id": nb.id,
            "filename": nb.filename,
            "title": nb.title,
            "service_type": nb.service_type,
            "capabilities": nb.capabilities,
            "default_gpu": nb.default_gpu,
            "default_port": nb.default_port,
            "requires_drive": nb.requires_drive,
            "startup_cells": nb.startup_cells,
            "actions": [a.model_dump() for a in nb.actions],
            "params": [p.model_dump() for p in params],
        }

    if name == "colab_list_presets":
        presets = (await db.execute(select(NotebookPreset).order_by(NotebookPreset.created_at.desc()))).scalars().all()
        return [
            {
                "id": p.id,
                "name": p.name,
                "notebook_id": p.notebook_id,
                "gpu_type": p.gpu_type,
                "mount_drive": p.mount_drive,
                "subdomain": p.subdomain,
                "idle_timeout_minutes": p.idle_timeout_minutes,
                "description": p.description,
            }
            for p in presets
        ]

    if name == "colab_list_runtimes":
        active_only = bool(args.get("active_only", False))
        rts = (await db.execute(select(RuntimeInstance).order_by(RuntimeInstance.created_at.desc()))).scalars().all()
        accs = {a.id: a.name for a in (await db.execute(select(ColabAccount))).scalars().all()}
        out = []
        for r in rts:
            if active_only and r.status in ("stopped", "error"):
                continue
            out.append(
                {
                    "id": r.id,
                    "session_name": r.session_name,
                    "account_id": r.account_id,
                    "account_name": accs.get(r.account_id, ""),
                    "notebook_id": r.notebook_id,
                    "gpu_type": r.gpu_type,
                    "status": r.status,
                    "service_type": r.service_type,
                    "public_url": r.public_url,
                    "local_upstream_url": r.local_upstream_url,
                    "drive_auth_url": r.drive_auth_url,
                    "estimated_cu_consumed": r.estimated_cu_consumed,
                }
            )
        return out

    if name == "colab_launch_notebook":
        acc = await _resolve_account_by_id_or_name(db, str(args["account"]))
        req = RuntimeLaunchRequest(
            account_id=acc.id,
            notebook_id=str(args["notebook_id"]),
            preset_id=args.get("preset_id"),
            gpu_type=args.get("gpu_type"),
            high_mem=bool(args.get("high_mem", True)),
            auto_retry_on_busy=args.get("auto_retry_on_busy", False),
            retry_interval_seconds=args.get("retry_interval_seconds", 15),
            max_queue_minutes=args.get("max_queue_minutes", 30),
            mount_drive=args.get("mount_drive"),
            subdomain=str(args.get("subdomain") or ""),
            cf_mode=args.get("cf_mode"),
            idle_timeout_minutes=int(args.get("idle_timeout_minutes", 25)),
            params=dict(args.get("params") or {}),
        )
        rt = await orchestrator.launch_runtime(db, req)
        wait_secs = float(args.get("wait_seconds") or 0)
        if wait_secs > 0:
            try:
                rt = await orchestrator.wait_until_running(
                    rt.id, timeout_seconds=min(wait_secs, 60.0)
                )
            except Exception:
                await db.refresh(rt)
        return {
            "runtime_id": rt.id,
            "milestones_path": f"/api/agent/runtimes/{rt.id}/milestones",
            "session_name": rt.session_name,
            "account_name": acc.name,
            "notebook_id": rt.notebook_id,
            "gpu_type": rt.gpu_type,
            "status": rt.status,
            "public_url": rt.public_url,
            "local_upstream_url": rt.local_upstream_url,
            "drive_auth_url": rt.drive_auth_url,
            "service_api_key": rt.service_api_key,
        }

    if name == "colab_get_runtime_status":
        rid = str(args["runtime_id"])
        rt = await db.get(RuntimeInstance, rid)
        if rt is None:
            raise ValueError(f"Runtime not found: {rid}")
        acc = await db.get(ColabAccount, rt.account_id)
        metrics = None
        if args.get("include_metrics", True) and rt.status == "running":
            try:
                metrics = (await orchestrator.probe_metrics(db, rid)).model_dump()
            except Exception:
                metrics = None
        return {
            "id": rt.id,
            "session_name": rt.session_name,
            "account_name": acc.name if acc else "",
            "notebook_id": rt.notebook_id,
            "gpu_type": rt.gpu_type,
            "status": rt.status,
            "service_type": rt.service_type,
            "public_url": rt.public_url,
            "local_upstream_url": rt.local_upstream_url,
            "drive_auth_url": rt.drive_auth_url,
            "error_message": rt.error_message,
            "service_api_key": rt.service_api_key,
            "metrics": metrics,
            "events": [e.model_dump() for e in orchestrator.get_events(rid)[-20:]],
        }

    if name == "colab_get_runtime_logs":
        rid = str(args["runtime_id"])
        tail = max(1, min(int(args.get("tail", 60)), 500))
        rt = await db.get(RuntimeInstance, rid)
        if rt is None:
            raise ValueError(f"Runtime not found: {rid}")
        lines = orchestrator.get_logs(rid)[-tail:]
        return {"runtime_id": rid, "status": rt.status, "lines": lines}

    if name == "colab_submit_drive_code":
        rt = await orchestrator.submit_drive_code(db, str(args["runtime_id"]), str(args["code"]))
        return {"runtime_id": rt.id, "status": rt.status}

    if name == "colab_exec_action":
        res = await orchestrator.exec_action_on_runtime(
            db,
            str(args["runtime_id"]),
            action_name=str(args["action"]),
            params=dict(args.get("params") or {}),
        )
        return res.model_dump()

    if name == "colab_exec_cells":
        cells = [int(c) for c in (args.get("cells") or [])]
        res = await orchestrator.exec_cells_on_runtime(
            db,
            str(args["runtime_id"]),
            cells=cells,
            params=dict(args.get("params") or {}),
        )
        return res.model_dump()

    if name == "colab_exec_code":
        res = await orchestrator.exec_code_on_runtime(
            db, str(args["runtime_id"]), str(args["code"])
        )
        return res.model_dump()

    if name == "colab_stop_runtime":
        rt = await orchestrator.stop_runtime(db, str(args["runtime_id"]), reason="Stopped via MCP")
        return {
            "runtime_id": rt.id,
            "status": rt.status,
            "estimated_cu_consumed": rt.estimated_cu_consumed,
        }

    if name == "colab_list_conversations":
        convs = (await db.execute(select(Conversation).order_by(Conversation.updated_at.desc()))).scalars().all()
        accs = {a.id: a.name for a in (await db.execute(select(ColabAccount))).scalars().all()}
        return [
            {
                "id": c.id,
                "title": c.title,
                "account_id": c.account_id,
                "account_name": accs.get(c.account_id, ""),
                "notebook_id": c.notebook_id,
                "gpu_type": c.gpu_type,
                "active_runtime_id": c.active_runtime_id,
                "auto_wake": c.auto_wake,
            }
            for c in convs
        ]

    if name == "colab_chat_conversation":
        cid = str(args["conversation_id"])
        conv = await db.get(Conversation, cid)
        if conv is None:
            raise ValueError(f"Conversation not found: {cid}")
        rt, auto_woke = await gateway_service.ensure_conversation_runtime(db, conv)
        user_msg = ConversationMessage(
            conversation_id=conv.id,
            role="user",
            content=str(args["message"]),
            account_id=conv.account_id,
            runtime_id=rt.id,
        )
        db.add(user_msg)
        await db.flush()
        payload = {
            "model": conv.model_name or "default",
            "messages": [{"role": "user", "content": str(args["message"])}],
            "temperature": float(args.get("temperature", 0.7)),
            "max_tokens": int(args.get("max_tokens", 2048)),
        }
        completion = await gateway_service.forward_chat_completion(db, conv, rt, payload)
        reply_text = ""
        choices = completion.get("choices") if isinstance(completion, dict) else None
        if isinstance(choices, list) and choices:
            reply_text = str((choices[0].get("message") or {}).get("content") or "")
        assistant_msg = ConversationMessage(
            conversation_id=conv.id,
            role="assistant",
            content=reply_text,
            account_id=conv.account_id,
            runtime_id=rt.id,
        )
        db.add(assistant_msg)
        await db.commit()
        return {
            "conversation_id": conv.id,
            "account_id": conv.account_id,
            "runtime_id": rt.id,
            "auto_woke": auto_woke,
            "reply": reply_text,
        }

    if name == "comfyui_list_workflows":
        rid = str(args["runtime_id"])
        workflows = await comfyui_service.list_workflows(db, rid)
        queue_status = await comfyui_service.get_queue_status(db, rid)
        return {
            "runtime_id": rid,
            "workflows": [w.model_dump() for w in workflows],
            "queue_status": queue_status.model_dump(),
        }

    if name == "comfyui_queue_workflow":
        rid = str(args["runtime_id"])
        req = ComfyQueueWorkflowRequest(
            workflow_name=args.get("workflow_name"),
            workflow_json=args.get("workflow_json"),
            positive_prompt=args.get("positive_prompt"),
            negative_prompt=args.get("negative_prompt"),
            seed=args.get("seed"),
            steps=args.get("steps"),
            width=args.get("width"),
            height=args.get("height"),
            frames=args.get("frames"),
            node_overrides=dict(args.get("node_overrides") or {}),
        )
        return (await comfyui_service.queue_workflow(db, rid, req)).model_dump()

    if name == "comfyui_get_result":
        return (
            await comfyui_service.get_job_result(
                db,
                str(args["runtime_id"]),
                str(args["prompt_id"]),
                wait_seconds=float(args.get("wait_seconds") or 0.0),
            )
        ).model_dump()

    if name == "comfyui_interrupt":
        return await comfyui_service.interrupt(db, str(args["runtime_id"]))

    if name == "studio_list_projects":
        projs = (
            await db.execute(select(StudioProject).order_by(StudioProject.created_at.asc()))
        ).scalars().all()
        return [(await studio_service.to_project_response(db, p)).model_dump() for p in projs]

    if name == "studio_list_workflows":
        stmt = select(StudioWorkflow).order_by(StudioWorkflow.is_builtin.desc(), StudioWorkflow.created_at.asc())
        if args.get("category"):
            stmt = stmt.where(StudioWorkflow.category == str(args["category"]))
        wfs = [studio_service.to_workflow_response(w) for w in (await db.execute(stmt)).scalars().all()]
        return [
            {
                "slug": w.slug,
                "name": w.name,
                "category": w.category,
                "engine_family": w.engine_family,
                "description": w.description,
                "is_builtin": w.is_builtin,
                "graph_source": w.graph_source,
                "default_params": w.default_params,
                "mapped_params": sorted(w.param_mapping),
                "required_models": w.required_models,
                "tags": w.tags,
            }
            for w in wfs
        ]

    if name == "studio_parse_prompts":
        return parse_mixed_prompts(str(args["raw_text"])).model_dump()

    if name == "studio_submit_task":
        account_id = None
        if args.get("account"):
            acc = await _resolve_account_by_id_or_name(db, str(args["account"]))
            account_id = acc.id
        req_model = StudioTaskCreateRequest(
            workflow_slug=str(args["workflow_slug"]),
            prompt=str(args["prompt"]),
            negative_prompt=str(args.get("negative_prompt") or ""),
            project_name=args.get("project_name"),
            account_id=account_id,
            runtime_id=args.get("runtime_id"),
            width=args.get("width"),
            height=args.get("height"),
            steps=args.get("steps"),
            cfg=args.get("cfg"),
            shift=args.get("shift"),
            seed=args.get("seed"),
            frames=args.get("frames"),
            moss_variant=args.get("moss_variant"),
            seedvr2_preset=args.get("seedvr2_preset"),
            reference_asset_ids=[str(a) for a in (args.get("reference_asset_ids") or [])],
            guide_tail_frames=args.get("guide_tail_frames"),
            node_overrides=dict(args.get("node_overrides") or {}),
            auto_dispatch=True,
        )
        task = await studio_service.create_snapshot_task(db, req_model)
        return (await studio_service.to_task_response(db, task)).model_dump()

    if name == "studio_list_tasks":
        limit = max(1, min(int(args.get("limit", 20)), 100))
        tasks = (
            await db.execute(select(StudioTask).order_by(StudioTask.created_at.desc()).limit(limit))
        ).scalars().all()
        return [(await studio_service.to_task_response(db, t)).model_dump() for t in tasks]

    if name == "studio_list_gallery":
        limit = max(1, min(int(args.get("limit", 30)), 200))
        stmt = select(GalleryAsset).order_by(GalleryAsset.created_at.desc()).limit(limit)
        if args.get("project_id"):
            stmt = stmt.where(GalleryAsset.project_id == str(args["project_id"]))
        if args.get("kind"):
            stmt = stmt.where(GalleryAsset.kind == str(args["kind"]))
        assets = list((await db.execute(stmt)).scalars().all())
        q = str(args.get("search") or "").strip().lower()
        if q:
            assets = [a for a in assets if q in a.prompt.lower() or q in a.filename.lower()]
        return [(await studio_service.to_asset_response(db, a)).model_dump() for a in assets]

    raise KeyError(f"Unknown MCP tool: {name}")


async def _read_resource(uri: str, db: AsyncSession) -> Any:
    if uri == "colab://accounts":
        return await _dispatch_tool("colab_list_accounts", {}, db)
    if uri == "colab://notebooks":
        return await _dispatch_tool("colab_list_notebooks", {}, db)
    if uri == "colab://runtimes":
        return await _dispatch_tool("colab_list_runtimes", {}, db)
    if uri == "colab://conversations":
        return await _dispatch_tool("colab_list_conversations", {}, db)
    if uri == "colab://gallery":
        return await _dispatch_tool("studio_list_gallery", {"limit": 30}, db)
    raise KeyError(f"Unknown MCP resource URI: {uri}")


@router.get("/api/agent/mcp-tools")
async def list_mcp_tools_for_ui(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    x_agent_key: Optional[str] = Header(default=None, alias="X-Agent-Key"),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    await resolve_agent_or_admin(
        db=db,
        bearer_token=credentials.credentials if credentials else None,
        x_agent_key=x_agent_key,
    )
    return {
        "server": SERVER_INFO,
        "protocol_version": MCP_PROTOCOL_VERSION,
        "endpoint": "/mcp",
        "tools": [
            {
                "name": t["name"],
                "scope": t["scope"],
                "description": t["description"],
            }
            for t in MCP_TOOLS_CATALOG
        ],
    }


@router.get("/mcp")
async def mcp_info() -> Dict[str, Any]:
    return {
        "name": SERVER_INFO["name"],
        "version": SERVER_INFO["version"],
        "protocol": "mcp-streamable-http",
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "transport": "POST /mcp (JSON-RPC 2.0) with Authorization: Bearer cwa_... or X-Agent-Key",
        "tool_count": len(MCP_TOOLS_CATALOG),
    }


@router.delete("/mcp")
async def mcp_close_session() -> Response:
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/mcp")
async def mcp_jsonrpc_endpoint(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    x_agent_key: Optional[str] = Header(default=None, alias="X-Agent-Key"),
    mcp_session_id: Optional[str] = Header(default=None, alias="Mcp-Session-Id"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    ctx: AgentAuthContext = await resolve_agent_or_admin(
        db=db,
        bearer_token=credentials.credentials if credentials else None,
        x_agent_key=x_agent_key,
    )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(_jsonrpc_err(None, -32700, "Parse error: invalid JSON"), status_code=400)

    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0" or "method" not in body:
        return JSONResponse(
            _jsonrpc_err(body.get("id") if isinstance(body, dict) else None, -32600, "Invalid JSON-RPC 2.0 request"),
            status_code=400,
        )

    req_id = body.get("id")
    method = str(body["method"])
    params = body.get("params") if isinstance(body.get("params"), dict) else {}
    session_id = mcp_session_id or f"mcp-{secrets.token_hex(8)}"
    headers = {"Mcp-Session-Id": session_id}

    # Notifications have no id
    if method == "notifications/initialized" or (method.startswith("notifications/") and req_id is None):
        return Response(status_code=status.HTTP_202_ACCEPTED, headers=headers)

    if method == "initialize":
        client_ver = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
        return JSONResponse(
            _jsonrpc_ok(
                req_id,
                {
                    "protocolVersion": client_ver,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"listChanged": False},
                    },
                    "serverInfo": SERVER_INFO,
                    "instructions": (
                        "Colab Web MCP Server: orchestrate multi-account Google Colab GPU notebooks, "
                        "run semantic notebook actions or ad-hoc code, manage Drive OAuth, and control ComfyUI workflows."
                    ),
                },
            ),
            headers=headers,
        )

    if method == "ping":
        return JSONResponse(_jsonrpc_ok(req_id, {}), headers=headers)

    if method == "tools/list":
        visible_tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "inputSchema": t["inputSchema"],
            }
            for t in MCP_TOOLS_CATALOG
            if ctx.has_scope(t["scope"])
        ]
        return JSONResponse(_jsonrpc_ok(req_id, {"tools": visible_tools}), headers=headers)

    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        required_scope = MCP_TOOL_SCOPE_MAP.get(tool_name)
        if required_scope is None:
            return JSONResponse(
                _jsonrpc_err(req_id, -32602, f"Unknown tool: {tool_name}"), headers=headers
            )
        if not ctx.has_scope(required_scope):
            return JSONResponse(
                _jsonrpc_ok(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": f"Permission denied: key '{ctx.principal_name}' lacks scope '{required_scope}'",
                            }
                        ],
                        "isError": True,
                    },
                ),
                headers=headers,
            )
        try:
            result_data = await _dispatch_tool(tool_name, tool_args, db)
            serialized = json.dumps(result_data, ensure_ascii=False, indent=2, default=str)
            safe_structured = json.loads(serialized)
            return JSONResponse(
                _jsonrpc_ok(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": serialized,
                            }
                        ],
                        "structuredContent": safe_structured
                        if isinstance(safe_structured, dict)
                        else {"items": safe_structured},
                        "isError": False,
                    },
                ),
                headers=headers,
            )
        except Exception as exc:
            return JSONResponse(
                _jsonrpc_ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                ),
                headers=headers,
            )

    if method == "resources/list":
        return JSONResponse(
            _jsonrpc_ok(req_id, {"resources": MCP_RESOURCES_CATALOG if ctx.has_scope("read") else []}),
            headers=headers,
        )

    if method == "resources/read":
        if not ctx.has_scope("read"):
            return JSONResponse(
                _jsonrpc_err(req_id, -32003, "Missing 'read' scope"), headers=headers
            )
        uri = str(params.get("uri") or "")
        try:
            data = await _read_resource(uri, db)
            return JSONResponse(
                _jsonrpc_ok(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(data, ensure_ascii=False, indent=2, default=str),
                            }
                        ]
                    },
                ),
                headers=headers,
            )
        except KeyError as exc:
            return JSONResponse(_jsonrpc_err(req_id, -32602, str(exc)), headers=headers)

    return JSONResponse(_jsonrpc_err(req_id, -32601, f"Method not found: {method}"), headers=headers)
