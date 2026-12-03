"""ComfyUI graph utilities.

Two jobs:

1. ``convert_ui_workflow`` turns a workflow saved from the ComfyUI editor (LiteGraph "UI format":
   ``nodes`` / ``links`` arrays, optionally with subgraphs) into the API "prompt" format that
   ``POST /prompt`` executes. This is what the ComfyUI frontend does in the browser before queueing;
   doing it server-side lets any workflow file sitting on a ComfyUI machine be driven over the API
   without a manual "Export (API)" step. It needs that machine's ``/object_info`` (node definitions)
   to know which widget value belongs to which input.

2. ``patch_prompt_graph`` applies user parameters (prompt, seed, size, frame count...) to an API graph
   by role rather than by hard-coded node id, following links to the constants that feed them.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

SUBGRAPH_INPUT_NODE = -10
SUBGRAPH_OUTPUT_NODE = -20
MODE_MUTED = 2
MODE_BYPASSED = 4

# Nodes that only exist in the editor and never reach the server.
NOTE_NODE_TYPES = {"Note", "MarkdownNote"}
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
CONTROL_AFTER_GENERATE_VALUES = {"fixed", "increment", "decrement", "randomize"}
UPLOAD_WIDGET_VALUES = {"image", "video", "audio"}
_UPLOAD_FLAGS = ("image_upload", "video_upload", "audio_upload", "upload")
_MISSING = object()


class WorkflowConversionError(ValueError):
    """The workflow cannot be converted (unknown format, or node types missing on the server)."""


@dataclass
class _Literal:
    value: Any


@dataclass
class _Scope:
    """One graph level: the root workflow, or one instance of a subgraph."""

    prefix: str
    nodes: Dict[Any, Dict[str, Any]]
    links: Dict[Any, Tuple[Any, int, Any, int]]
    definition: Optional[Dict[str, Any]] = None
    instance: Optional[Dict[str, Any]] = None
    parent: Optional["_Scope"] = None
    children: Dict[Any, "_Scope"] = field(default_factory=dict)


@dataclass
class ConversionResult:
    prompt: Dict[str, Any]
    warnings: List[str]


# --------------------------------------------------------------------------------------
# Format detection
# --------------------------------------------------------------------------------------


def is_ui_workflow(data: Any) -> bool:
    """LiteGraph editor format: a top-level ``nodes`` array (API format is a dict of nodes by id)."""
    return isinstance(data, dict) and isinstance(data.get("nodes"), list)


def graph_is_executable(graph: Any) -> bool:
    """A runnable API graph wires nodes together: some input must be a ``[node_id, slot]`` link."""
    if not isinstance(graph, dict) or is_ui_workflow(graph):
        return False
    for node in graph.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for value in inputs.values():
            if _as_link(value, graph) is not None:
                return True
    return False


def _as_link(value: Any, graph: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    if (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], (str, int))
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
        and str(value[0]) in graph
    ):
        return str(value[0]), value[1]
    return None


# --------------------------------------------------------------------------------------
# UI workflow -> API prompt
# --------------------------------------------------------------------------------------


def _normalise_links(raw_links: Any) -> Dict[Any, Tuple[Any, int, Any, int]]:
    """Links come as arrays ``[id, from, from_slot, to, to_slot, type]`` or as objects."""
    links: Dict[Any, Tuple[Any, int, Any, int]] = {}
    for link in raw_links or []:
        if isinstance(link, (list, tuple)) and len(link) >= 5:
            links[link[0]] = (link[1], int(link[2]), link[3], int(link[4]))
        elif isinstance(link, dict) and "id" in link:
            links[link["id"]] = (
                link.get("origin_id"),
                int(link.get("origin_slot") or 0),
                link.get("target_id"),
                int(link.get("target_slot") or 0),
            )
    return links


def _parse_input_spec(raw: Any) -> Tuple[Any, Dict[str, Any]]:
    if isinstance(raw, (list, tuple)) and raw:
        opts = raw[1] if len(raw) > 1 and isinstance(raw[1], dict) else {}
        return raw[0], opts
    return raw, {}


def _is_widget_input(input_type: Any, opts: Dict[str, Any]) -> bool:
    """Inputs the editor renders as a widget (and therefore stores in ``widgets_values``)."""
    if opts.get("forceInput"):
        return False
    if isinstance(input_type, list):  # legacy combo: the type *is* the list of choices
        return True
    if isinstance(input_type, str):
        return input_type.upper() in WIDGET_TYPES or input_type == "COMFY_DYNAMICCOMBO_V3"
    return False


def _type_is_widget(type_name: Any) -> bool:
    return isinstance(type_name, str) and type_name.upper() in WIDGET_TYPES


class _Converter:
    def __init__(self, workflow: Dict[str, Any], object_info: Dict[str, Any]) -> None:
        self.object_info = object_info
        self.subgraphs: Dict[str, Dict[str, Any]] = {
            str(sg.get("id")): sg
            for sg in ((workflow.get("definitions") or {}).get("subgraphs") or [])
            if isinstance(sg, dict) and sg.get("id")
        }
        self.prompt: Dict[str, Any] = {}
        self.warnings: List[str] = []
        self.missing: Set[str] = set()
        self.root = _Scope(prefix="", nodes=self._index_nodes(workflow), links=_normalise_links(workflow.get("links")))

    @staticmethod
    def _index_nodes(graph: Dict[str, Any]) -> Dict[Any, Dict[str, Any]]:
        return {
            node["id"]: node
            for node in graph.get("nodes") or []
            if isinstance(node, dict) and "id" in node
        }

    # ---- scopes -------------------------------------------------------------------

    def _child_scope(self, scope: _Scope, instance: Dict[str, Any]) -> _Scope:
        key = instance["id"]
        if key not in scope.children:
            definition = self.subgraphs[str(instance.get("type"))]
            scope.children[key] = _Scope(
                prefix=f"{scope.prefix}{key}:",
                nodes=self._index_nodes(definition),
                links=_normalise_links(definition.get("links")),
                definition=definition,
                instance=instance,
                parent=scope,
            )
        return scope.children[key]

    # ---- link resolution ----------------------------------------------------------

    def _resolve_link(self, scope: _Scope, link_id: Any, depth: int = 0) -> Any:
        link = scope.links.get(link_id)
        if link is None:
            return None
        return self._resolve_output(scope, link[0], link[1], depth + 1)

    def _resolve_output(self, scope: _Scope, node_id: Any, slot: int, depth: int = 0) -> Any:
        """Find what really produces this output: a ``(prompt_id, slot)`` pair, a literal, or None."""
        if depth > 96:  # cyclic / pathological graph
            return None
        if node_id == SUBGRAPH_INPUT_NODE:
            return self._resolve_subgraph_input(scope, slot, depth)
        node = scope.nodes.get(node_id)
        if node is None:
            return None
        node_type = str(node.get("type"))
        mode = node.get("mode", 0)

        if mode == MODE_MUTED:
            return None
        if mode == MODE_BYPASSED:
            return self._resolve_bypass(scope, node, slot, depth)
        if node_type in self.subgraphs:
            child = self._child_scope(scope, node)
            for origin_id, origin_slot, target_id, target_slot in child.links.values():
                if target_id == SUBGRAPH_OUTPUT_NODE and target_slot == slot:
                    return self._resolve_output(child, origin_id, origin_slot, depth + 1)
            return None
        if node_type == "Reroute":
            first = (node.get("inputs") or [{}])[0]
            return self._resolve_link(scope, first.get("link"), depth) if first.get("link") is not None else None
        if node_type == "PrimitiveNode":  # legacy editor-only constant
            values = node.get("widgets_values")
            return _Literal(values[0]) if isinstance(values, list) and values else None
        if node_type in NOTE_NODE_TYPES:
            return None
        return (f"{scope.prefix}{node_id}", slot)

    def _resolve_bypass(self, scope: _Scope, node: Dict[str, Any], slot: int, depth: int) -> Any:
        """A bypassed node forwards the first connected input of the same type as the output."""
        outputs = node.get("outputs") or []
        inputs = [inp for inp in node.get("inputs") or [] if isinstance(inp, dict)]
        out_type = outputs[slot].get("type") if slot < len(outputs) and isinstance(outputs[slot], dict) else None
        ordered = ([inputs[slot]] if slot < len(inputs) else []) + inputs
        for inp in ordered:
            if inp.get("link") is not None and (out_type is None or inp.get("type") == out_type):
                return self._resolve_link(scope, inp["link"], depth)
        return None

    def _subgraph_widget_slots(self, scope: _Scope) -> List[int]:
        """Indices of subgraph inputs that surface as widgets on the instance node."""
        definition = scope.definition or {}
        slots: List[int] = []
        for index, spec in enumerate(definition.get("inputs") or []):
            if not isinstance(spec, dict) or not _type_is_widget(spec.get("type")):
                continue
            # A primitive-typed input wired to a plain socket (no widget) is not a widget either.
            target_has_widget = True
            for link_id in spec.get("linkIds") or []:
                link = scope.links.get(link_id)
                target = scope.nodes.get(link[2]) if link else None
                target_inputs = (target or {}).get("inputs") or []
                if target is not None and link[3] < len(target_inputs):
                    target_has_widget = bool(target_inputs[link[3]].get("widget"))
                break
            if target_has_widget:
                slots.append(index)
        return slots

    def _resolve_subgraph_input(self, scope: _Scope, slot: int, depth: int) -> Any:
        definition, instance, parent = scope.definition, scope.instance, scope.parent
        if definition is None or instance is None or parent is None:
            return None
        inputs_def = definition.get("inputs") or []
        if slot >= len(inputs_def) or not isinstance(inputs_def[slot], dict):
            return None
        name = inputs_def[slot].get("name")

        # 1. Wired from the parent graph.
        for inp in instance.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("name") == name and inp.get("link") is not None:
                resolved = self._resolve_link(parent, inp["link"], depth)
                if resolved is not None:
                    return resolved

        # 2. Promoted widget whose value is stored on the instance: one value per widget input, in order.
        values = instance.get("widgets_values")
        if isinstance(values, list) and values:
            widget_slots = self._subgraph_widget_slots(scope)
            if len(widget_slots) == len(values):
                if slot in widget_slots:
                    return _Literal(values[widget_slots.index(slot)])
            else:
                note = (
                    f"子图「{definition.get('name') or instance.get('type')}」实例的控件值数量"
                    f"（{len(values)}）与可提升输入数量（{len(widget_slots)}）不一致，已改用子图内部默认值"
                )
                if note not in self.warnings:
                    self.warnings.append(note)
        elif isinstance(values, dict) and name in values:
            return _Literal(values[name])

        # 3. Proxy widget: the inner node keeps the value in its own widgets_values.
        return None

    # ---- node emission ------------------------------------------------------------

    def _node_inputs(self, scope: _Scope, node: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
        values = node.get("widgets_values")
        sockets = {
            inp["name"]: inp
            for inp in node.get("inputs") or []
            if isinstance(inp, dict) and inp.get("name")
        }
        inputs: Dict[str, Any] = {}
        declared_names: Set[str] = set()
        state = {"cursor": 0, "ran_short": False}

        def consume(declared: Any, prefix: str) -> None:
            """Walk a node's (or a dynamic option's) declared inputs in definition order."""
            ordered: List[Tuple[str, Any]] = []
            for section in ("required", "optional"):
                section_inputs = (declared or {}).get(section) or {}
                if isinstance(section_inputs, dict):
                    ordered.extend(section_inputs.items())

            for short_name, raw in ordered:
                name = f"{prefix}{short_name}"
                declared_names.add(name)
                input_type, opts = _parse_input_spec(raw)
                widget_value: Any = _MISSING
                if _is_widget_input(input_type, opts):
                    if isinstance(values, list):
                        if state["cursor"] < len(values):
                            widget_value = values[state["cursor"]]
                            state["cursor"] = self._skip_companion_widgets(
                                values, state["cursor"] + 1, short_name, input_type, opts
                            )
                        else:
                            state["ran_short"] = True
                    elif isinstance(values, dict) and name in values:
                        widget_value = values[name]

                link_id = (sockets.get(name) or {}).get("link")
                resolved = self._resolve_link(scope, link_id) if link_id is not None else None
                if isinstance(resolved, _Literal):
                    inputs[name] = resolved.value
                elif resolved is not None:
                    inputs[name] = [resolved[0], resolved[1]]
                elif widget_value is not _MISSING:
                    inputs[name] = widget_value

                # A dynamic combo selects one option; that option's own inputs follow it, addressed
                # as "<combo>.<input>" both in the editor and in the API prompt.
                if input_type == "COMFY_DYNAMICCOMBO_V3" and name in inputs and not isinstance(inputs[name], list):
                    for option in opts.get("options") or []:
                        if isinstance(option, dict) and option.get("key") == inputs[name]:
                            consume(option.get("inputs"), f"{name}.")
                            break

        consume(spec.get("input"), "")

        # Sockets the definition does not list by name (auto-growing inputs such as "values.a").
        for name, socket in sockets.items():
            if name in declared_names or socket.get("link") is None:
                continue
            resolved = self._resolve_link(scope, socket["link"])
            if isinstance(resolved, _Literal):
                inputs[name] = resolved.value
            elif resolved is not None:
                inputs[name] = [resolved[0], resolved[1]]

        if state["ran_short"]:
            self.warnings.append(
                f"节点 {scope.prefix}{node.get('id')}（{node.get('type')}）保存的控件值少于节点定义，"
                "缺少的输入将使用服务端默认值（工作流可能是用旧版节点保存的）"
            )
        return inputs

    @staticmethod
    def _skip_companion_widgets(values: List[Any], cursor: int, name: str, input_type: Any, opts: Dict[str, Any]) -> int:
        """Skip editor-only widgets that follow a real one in ``widgets_values``."""
        if cursor >= len(values):
            return cursor
        nxt = values[cursor]
        seed_like = bool(opts.get("control_after_generate")) or name in ("seed", "noise_seed")
        if seed_like and isinstance(nxt, str) and nxt in CONTROL_AFTER_GENERATE_VALUES:
            return cursor + 1
        if any(opts.get(flag) for flag in _UPLOAD_FLAGS) and isinstance(nxt, str) and nxt in UPLOAD_WIDGET_VALUES:
            return cursor + 1
        return cursor

    def _emit(self, scope: _Scope) -> None:
        for node_id, node in scope.nodes.items():
            node_type = str(node.get("type"))
            if node.get("mode", 0) in (MODE_MUTED, MODE_BYPASSED):
                continue
            if node_type in self.subgraphs:
                self._emit(self._child_scope(scope, node))
                continue
            if node_type in NOTE_NODE_TYPES or node_type in ("Reroute", "PrimitiveNode"):
                continue
            spec = self.object_info.get(node_type)
            if not isinstance(spec, dict):
                self.missing.add(node_type)
                continue
            self.prompt[f"{scope.prefix}{node_id}"] = {
                "class_type": node_type,
                "inputs": self._node_inputs(scope, node, spec),
                "_meta": {"title": str(node.get("title") or spec.get("display_name") or node_type)},
            }

    def run(self) -> ConversionResult:
        self._emit(self.root)
        if self.missing:
            raise WorkflowConversionError(
                "这台 ComfyUI 上缺少工作流用到的节点类型：" + "、".join(sorted(self.missing))
                + "。请先安装对应的自定义节点（或更新 ComfyUI）后重试。"
            )
        if not self.prompt:
            raise WorkflowConversionError("工作流里没有可执行的节点。")
        return ConversionResult(prompt=self.prompt, warnings=self.warnings)


def convert_ui_workflow(workflow: Dict[str, Any], object_info: Dict[str, Any]) -> ConversionResult:
    """Convert an editor-format workflow into an API prompt using the server's node definitions."""
    if not is_ui_workflow(workflow):
        raise WorkflowConversionError("不是 ComfyUI 编辑器保存的工作流（缺少 nodes 数组）。")
    if not isinstance(object_info, dict) or not object_info:
        raise WorkflowConversionError("无法读取 ComfyUI 的节点定义（/object_info），不能转换工作流。")
    return _Converter(workflow, object_info).run()


# --------------------------------------------------------------------------------------
# Semantic parameter patching on an API graph
# --------------------------------------------------------------------------------------

_FRAME_KEYS = ("length", "num_frames", "frames", "video_frames")
_SEED_KEYS = ("noise_seed", "seed")
_POSITIVE_TEXT_KEYS = ("text", "prompt", "positive_prompt")
_NEGATIVE_TEXT_KEYS = ("negative_prompt", "negative")


def _is_constant_node(node: Any) -> bool:
    """Primitive value nodes: one literal ``value`` input that everything downstream reads."""
    if not isinstance(node, dict) or not str(node.get("class_type") or "").startswith("Primitive"):
        return False
    inputs = node.get("inputs")
    return isinstance(inputs, dict) and "value" in inputs and not isinstance(inputs["value"], list)


def _find_constant_source(
    graph: Dict[str, Any], link: Tuple[str, int], want: type, depth: int = 0, seen: Optional[Set[str]] = None
) -> Optional[str]:
    """Walk upstream from a link to the primitive constant (of the wanted type) that feeds it."""
    seen = seen if seen is not None else set()
    node_id = link[0]
    if depth > 8 or node_id in seen:
        return None
    seen.add(node_id)
    node = graph.get(node_id)
    if not isinstance(node, dict):
        return None
    if _is_constant_node(node):
        value = node["inputs"]["value"]
        matches = isinstance(value, want) and not (want is not bool and isinstance(value, bool))
        return node_id if matches else None
    for value in (node.get("inputs") or {}).values():
        upstream = _as_link(value, graph)
        if upstream is not None:
            found = _find_constant_source(graph, upstream, want, depth + 1, seen)
            if found is not None:
                return found
    return None


def _set_text(graph: Dict[str, Any], node_id: str, key: str, text: str, changes: List[str], role: str) -> bool:
    inputs = graph[node_id]["inputs"]
    link = _as_link(inputs.get(key), graph)
    if link is not None:
        source = _find_constant_source(graph, link, str)
        if source is None:
            return False
        graph[source]["inputs"]["value"] = text
        changes.append(f"{source}.inputs.value ({role})")
        return True
    inputs[key] = text
    changes.append(f"{node_id}.inputs.{key} ({role})")
    return True


def _set_number(
    graph: Dict[str, Any],
    node_id: str,
    key: str,
    value: int,
    changes: List[str],
    *,
    replace_computed_link: bool,
) -> bool:
    """Set a numeric input. A link to a primitive constant updates the constant (so every consumer
    follows); a link to anything else is only replaced by the literal when ``replace_computed_link``."""
    inputs = graph[node_id]["inputs"]
    current = inputs.get(key)
    link = _as_link(current, graph)
    if link is None:
        if isinstance(current, bool) or not isinstance(current, (int, float)):
            return False
        inputs[key] = int(value)
        changes.append(f"{node_id}.inputs.{key}")
        return True
    source = link[0]
    if _is_constant_node(graph.get(source)):
        const_value = graph[source]["inputs"]["value"]
        if isinstance(const_value, bool) or not isinstance(const_value, (int, float)):
            return False
        graph[source]["inputs"]["value"] = int(value)
        changes.append(f"{source}.inputs.value (via {node_id}.{key})")
        return True
    if replace_computed_link:
        inputs[key] = int(value)
        changes.append(f"{node_id}.inputs.{key} (replaced link)")
        return True
    return False


def _conditioning_roles(graph: Dict[str, Any]) -> Dict[str, str]:
    """Classify nodes as feeding a ``positive`` or ``negative`` input somewhere downstream."""
    roles: Dict[str, Set[str]] = {}
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        for key, value in (node.get("inputs") or {}).items():
            link = _as_link(value, graph)
            if link is None:
                continue
            low = key.lower()
            if "negative" in low:
                roles.setdefault(link[0], set()).add("negative")
            elif "positive" in low:
                roles.setdefault(link[0], set()).add("positive")
    return {node_id: next(iter(found)) for node_id, found in roles.items() if len(found) == 1}


def _apply_overrides(graph: Dict[str, Any], overrides: Dict[str, Any], changes: List[str]) -> None:
    """Explicit dot-path overrides, e.g. ``{"6.inputs.text": "hi", "128:74.width": 832}``."""
    for path_key, val in (overrides or {}).items():
        parts = [p for p in str(path_key).split(".") if p]
        if len(parts) < 2:
            continue
        node_id = parts[0]
        if node_id not in graph or not isinstance(graph[node_id], dict):
            continue
        cursor: Any = graph[node_id]
        # Shorthand "<node_id>.<input_name>" as well as "<node_id>.inputs.<input_name>"
        if len(parts) == 2 and parts[1] != "inputs" and isinstance(cursor.get("inputs"), dict):
            cursor["inputs"][parts[1]] = val
            changes.append(f"{node_id}.inputs.{parts[1]}")
            continue
        for seg in parts[1:-1]:
            if not isinstance(cursor, dict):
                cursor = None
                break
            cursor = cursor.setdefault(seg, {})
        if isinstance(cursor, dict):
            cursor[parts[-1]] = val
            changes.append(str(path_key))


def patch_prompt_graph(
    graph: Dict[str, Any],
    *,
    positive_prompt: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    steps: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    frames: Optional[int] = None,
    node_overrides: Optional[Dict[str, Any]] = None,
    extra_inputs: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Patch an API-format prompt graph by semantic role and/or explicit dot-path overrides.

    ``extra_inputs`` maps an input name (``cfg``, ``denoise``, ``sampler_name``...) to a value that is
    written to every node holding that input as a plain value; linked inputs are left alone.
    """
    patched = copy.deepcopy(graph)
    changes: List[str] = []
    roles = _conditioning_roles(patched)

    def title_of(node: Dict[str, Any]) -> str:
        meta = node.get("_meta")
        return str(meta.get("title") or "").lower() if isinstance(meta, dict) else ""

    def nodes() -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for node_id, node in patched.items():
            if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
                yield node_id, node, node["inputs"]

    # ---- prompts ------------------------------------------------------------------
    pos_done = neg_done = False
    unlabelled: List[Tuple[str, str]] = []
    for node_id, node, inputs in nodes():
        cls_low = str(node.get("class_type") or "").lower()
        title = title_of(node)

        # Nodes with a dedicated negative-prompt field (generation nodes that take both texts).
        for key in _NEGATIVE_TEXT_KEYS:
            if key in inputs and negative_prompt is not None and not neg_done:
                if isinstance(inputs[key], str) or _as_link(inputs[key], patched):
                    neg_done = _set_text(patched, node_id, key, negative_prompt, changes, "negative_prompt")

        key = next((k for k in _POSITIVE_TEXT_KEYS if k in inputs), None)
        if key is None:
            continue
        is_text_node = "cliptextencode" in cls_low or "textencode" in cls_low or "prompt" in cls_low
        # A generic "text" input is only a prompt on text-encoding nodes; "prompt" keys always are.
        if key == "text" and not is_text_node:
            continue
        if not (isinstance(inputs[key], str) or _as_link(inputs[key], patched)):
            continue

        role = roles.get(node_id)
        if role is None:
            if "neg" in title or "negative" in title or "反向" in title:
                role = "negative"
            elif "pos" in title or "positive" in title or "正向" in title:
                role = "positive"
        if role == "negative":
            if negative_prompt is not None and not neg_done:
                neg_done = _set_text(patched, node_id, key, negative_prompt, changes, "negative_prompt")
        elif role == "positive":
            if positive_prompt is not None and not pos_done:
                pos_done = _set_text(patched, node_id, key, positive_prompt, changes, "positive_prompt")
        else:
            unlabelled.append((node_id, key))

    # Fallback for graphs whose text nodes carry no hint at all: first is positive, second negative.
    if positive_prompt is not None and not pos_done and unlabelled:
        node_id, key = unlabelled.pop(0)
        pos_done = _set_text(patched, node_id, key, positive_prompt, changes, "positive_prompt")
    if negative_prompt is not None and not neg_done and unlabelled:
        node_id, key = unlabelled.pop(0)
        neg_done = _set_text(patched, node_id, key, negative_prompt, changes, "negative_prompt")

    # ---- numbers ------------------------------------------------------------------
    for node_id, node, inputs in nodes():
        if _is_constant_node(node):
            continue  # constants are updated through the inputs that read them
        if seed is not None:
            for key in _SEED_KEYS:
                if key in inputs:
                    _set_number(patched, node_id, key, seed, changes, replace_computed_link=False)
                    break
        # Steps are often coupled to other values inside a workflow (split points of a two-stage
        # sampler, turbo switches), so a computed link is left for the workflow to manage.
        if steps is not None and "steps" in inputs:
            _set_number(patched, node_id, "steps", steps, changes, replace_computed_link=False)
        # Size and frame count are plain quantities: an explicit request wins over selector/maths nodes.
        if width is not None and "width" in inputs:
            _set_number(patched, node_id, "width", width, changes, replace_computed_link=True)
        if height is not None and "height" in inputs:
            _set_number(patched, node_id, "height", height, changes, replace_computed_link=True)
        if frames is not None:
            for key in _FRAME_KEYS:
                if key in inputs:
                    _set_number(patched, node_id, key, frames, changes, replace_computed_link=True)
                    break

    for input_name, value in (extra_inputs or {}).items():
        if value is None:
            continue
        for node_id, node, inputs in nodes():
            if _is_constant_node(node) or input_name not in inputs:
                continue
            current = inputs[input_name]
            if isinstance(current, list) or isinstance(current, bool) != isinstance(value, bool):
                continue
            inputs[input_name] = value
            changes.append(f"{node_id}.inputs.{input_name}")

    _apply_overrides(patched, node_overrides or {}, changes)
    return patched, changes
