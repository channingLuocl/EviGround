"""Route only the resumed Nr3D worker requests by input modality."""

from contextvars import ContextVar
import json
import os
from pathlib import Path


ROUTES = {
    "text": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-5.3",
    },
    "image": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3.5-flash",
    },
}
ROUTE_REVISION = "evidence-checklist-v2"
DAG_ROUTE_REVISION = "dag-schema-v2-support-hint-v1"
QUERY_SUPPORT_HINT = (
    '\nUse only the listed enum values in Relations[].relation. For an unsupported contact or support '
    'condition (e.g. "on" or "on top of"), use relation="other" and copy the same exact full condition '
    'phrase into Unhandled. Keep both category bindings. Do not replace contact or support with above or near.'
)
DAG_CHECKLIST = """Before returning the monitor JSON, verify the entire graph:
- Use 2-12 unique, stable task IDs such as n0 and n1. Put q0 and other requirement IDs in condition_ids only. Every dependency and current_node_id must name a node present in nodes. The graph must be acyclic.
- Each node quotes exact text from description in source_quotes. Across the nodes, cover all monitor_requirements IDs, including q0. Include a short, nonempty revision_reason even when the plan is unchanged.
- Exactly one node has kind=verification and allowed_actions=["finish"]. It must depend directly or indirectly on every other node. Put only inspect or measure in other pending nodes' allowed_actions, and use a ready pending node for a tool call.
- For a pending node, use conclusion="" (a string), evidence_ids=[], and excluded_target_ids=[]. Completed nodes need a supported conclusion and real evidence_ids. Keep previously accepted, unchanged nodes and use the returned task_dag when correcting an invalid plan.
- Submit a target only when the current node is final verification, all nodes are completed, exactly that ID is still active, and unresolved=[]. If the action schema allows only finish and the evidence is insufficient, return predicted_id=null with the essential gap. Do not invent evidence or exclude rivals merely to force a result."""


def evidence_checklist(messages, response_schema):
    if not response_schema or response_schema["name"] != "react_action":
        return messages
    fields = response_schema["schema"]["properties"]
    if "monitor" in fields:
        user = messages[-1]
        content = user["content"]
        state = json.loads(content[0]["text"])
        actions = fields["action"].get("enum", [])
        requirements = [row["id"] for row in state.get("monitor_requirements", [])]
        guidance = [
            "Allowed top-level action values for this request: " + json.dumps(actions),
            "Cover EACH of these IDs in at least one node's condition_ids: " + json.dumps(requirements),
        ]
        if actions == ["finish"]:
            guidance.append('Use action="finish". If evidence is insufficient, use predicted_id=null and explain the gap in unresolved.')
        return [*messages[:-1], {**user, "content": [
            *content, {"type": "text", "text": "\n".join([*guidance, DAG_CHECKLIST])},
        ]}]
    if "condition_checks" not in fields:
        return messages
    user = messages[-1]
    content = user["content"]
    state = json.loads(content[0]["text"])
    guidance = [
        "Write judgments in the JSON condition_checks array. Evidence prose alone does not count.",
        "Before a finish with an ID, check every requirement for that ID with supports, including q0.",
        "Give each other allowed ID one evidence-backed rules_out check, including rivals absent from your prose.",
        "Use only evidence_id values that cover the checked target. Earlier accepted checks carry forward.",
        "If a required check lacks evidence and tools remain, inspect or measure it instead of repeating finish.",
        "Use unresolved=[] when submitting an ID. Use a null ID if an essential gap remains at final verification.",
    ]
    previous = state.get("previous_actions") or []
    target = previous[-1].get("predicted_id") if previous and isinstance(previous[-1], dict) else None
    if target is not None:
        checks = state["condition_checks"]
        supported = {check["condition_id"] for check in checks
                     if check["target_id"] == target and check["verdict"] == "supports"}
        excluded = {check["target_id"] for check in checks if check["verdict"] == "rules_out"}
        missing = [row["id"] for row in state["condition_requirements"] if row["id"] not in supported]
        rivals = sorted(set(state["allowed_target_ids"]) - excluded - {target})
        if missing or rivals:
            guidance.append(
                f"If you still choose {target}, missing supports: {missing}. "
                f"Rivals still missing rules_out: {rivals}. Cite existing evidence where it suffices."
            )
    return [*messages[:-1], {**user, "content": [*content, {"type": "text", "text": "\n".join(guidance)}]}]


def constrain_snapshot_node_actions(wire):
    monitor = wire["schema"]["properties"]["monitor"].get("properties", {})
    node = monitor.get("nodes", {}).get("items", {})
    fields = node.get("properties", {})
    if "condition_ids" not in fields:
        return wire
    kinds = fields["kind"]["enum"]
    actions = fields["allowed_actions"]
    evidence = {**node, "properties": {
        **fields, "kind": {"type": "string", "enum": [kind for kind in kinds if kind != "verification"]},
        "allowed_actions": {**actions, "items": {
            "type": "string", "enum": [action for action in actions["items"]["enum"] if action != "finish"],
        }},
    }}
    verification = {**node, "properties": {
        **fields, "kind": {"type": "string", "enum": ["verification"]},
        "allowed_actions": {"type": "array", "items": {"type": "string", "enum": ["finish"]},
                            "minItems": 1, "maxItems": 1},
    }}
    monitor["nodes"]["items"] = {"anyOf": [evidence, verification]}
    return wire


def load_keys():
    config = Path.home() / ".config/eviground"
    image = json.loads((config / "scanrefer-bailian-vision.json").read_text())
    text = json.loads((config / "scanrefer-three-providers.json").read_text())["channels"]
    keys = {}
    for name, entries in (("image", [image]), ("text", text)):
        key, = [entry.get("key", "").strip() for entry in entries
                if all(entry.get(k) == v for k, v in ROUTES[name].items())]
        if not key:
            raise ValueError(f"Missing credential for Nr3D {name} route")
        keys[name] = key
    return keys


def install(keys):
    from eviground.api import client, usage_log

    current = ContextVar("nr3d_request_modality", default=None)
    original_chat = client.chat
    original_settings = client._settings
    original_options = client.request_options
    original_log = usage_log.log_attempt
    revision = (DAG_ROUTE_REVISION if os.getenv("EVIGROUND_DAG_MONITOR_ENABLED") == "1"
                else ROUTE_REVISION)

    def chat(messages, **kwargs):
        has_images = any(
            isinstance(message.get("content"), list)
            and any(part.get("type") == "image_url" for part in message["content"])
            for message in messages
        )
        token = current.set("image" if has_images else "text")
        try:
            response_schema = kwargs.get("response_schema")
            if not has_images and response_schema and response_schema["name"] == "query_parser":
                system = messages[0]
                messages = [{**system, "content": system["content"] + QUERY_SUPPORT_HINT}, *messages[1:]]
            return original_chat(evidence_checklist(messages, response_schema), **kwargs)
        finally:
            current.reset(token)

    def settings():
        name = current.get()
        if name is None:
            return original_settings()
        route = ROUTES[name]
        return route["base_url"], route["model"], keys[name]

    def options(max_tokens, temperature, json_mode, response_schema=None):
        values = original_options(max_tokens, temperature, json_mode, response_schema)
        name = current.get()
        if name is None:
            return values
        values.pop("thinking", None)
        values.pop("enable_thinking", None)
        if json_mode:
            # The frozen client still enforces the full schema locally.
            values["response_format"] = {"type": "json_object"}
        if name == "image":
            values["enable_thinking"] = False
            if response_schema and response_schema["name"] == "abstention_choice":
                values["response_format"] = {
                    "type": "json_schema", "json_schema": client._wire_schema(response_schema),
                }
            elif (response_schema and response_schema["name"] == "react_action"
                    and "monitor" in response_schema["schema"]["properties"]):
                values["response_format"] = {
                    "type": "json_schema",
                    "json_schema": constrain_snapshot_node_actions(client._wire_schema(response_schema)),
                }
        else:
            values["thinking"] = {"type": "enabled"}
            values["reasoning_effort"] = "low"
        return values

    def log_attempt(attempt_id, event, **fields):
        name = current.get()
        if name is not None and event == "started":
            fields.update(endpoint=ROUTES[name]["base_url"] + "/chat/completions",
                          contains_images=name == "image", route_revision=revision)
        return original_log(attempt_id, event, **fields)

    client.chat = chat
    client._settings = settings
    client.request_options = options
    usage_log.log_attempt = log_attempt
