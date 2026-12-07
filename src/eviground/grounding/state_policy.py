"""Evidence-state triggers and action bounds for the ReAct controller."""

from eviground.categories.retrieval import retrieval_category
from eviground.grounding.settings import stagnation_rounds, state_coverage

MODES = ("REVISE", "FINISH", "VERIFY", "EXPLORE", "FINALIZE")

_GUIDANCE = {
    "REVISE": "Recheck conflicting evidence and its dependencies. Reopen affected stages or "
              "restore candidates when supported. Finish if the revised evidence supports it.",
    "FINISH": "Finish using the verified evidence for the remaining target.",
    "VERIFY": "Inspect or measure only active targets and objects relevant to unresolved "
              "conditions. Finish if the retained evidence meets the verification requirements.",
    "EXPLORE": "Compare plausible targets and references. Acquire evidence that distinguishes "
               "them and addresses conditions that still lack support.",
    "FINALIZE": "Finish with the retained evidence. Return null and state what evidence is "
                "missing if the evidence cannot support a valid target.",
}


def features(state, monitor, step, decision_limit, remaining_tools, stagnant):
    nodes = (state.get("task_dag") or {}).get("nodes", ())
    completed = sum(node["status"] == "completed" for node in nodes)
    event = monitor.history[-1] if monitor is not None and monitor.history else {}
    return {
        "progress": step / max(decision_limit - 1, 1),
        "n_active": len(state.get("active_target_ids", state.get("allowed_target_ids", ()))),
        "n_ready": len(state.get("ready_node_ids", ())),
        "n_pending": len(nodes) - completed,
        "coverage": completed / len(nodes) if nodes else 0.0,
        "conflict": bool(state.get("discarded_exclusions") or any(
            event.get(key) for key in ("invalidated_node_ids", "reopened_completed_node_ids",
                                       "reactivated_target_ids"))),
        "stagnant": stagnant,
        "remaining_tools": remaining_tools,
        "repeated": bool(state.get("unavailable_evidence_actions")),
        "top1_inspected": not state.get("required_inspection_ids"),
    }


def choose(f):
    if f["conflict"]:
        return "REVISE", "conflicting_evidence"
    if f["n_active"] == 1 and f["coverage"] == 1 and f["top1_inspected"]:
        return "FINISH", "verified_target"
    if f["n_active"] <= 2 or f["n_ready"] > 0:
        return "VERIFY", "few_active_targets" if f["n_active"] <= 2 else "ready_conditions"
    if f["n_active"] > 2 and f["coverage"] < state_coverage():
        return "EXPLORE", "low_coverage"
    if f["stagnant"] >= stagnation_rounds():
        return "FINALIZE", "stagnation"
    if f["remaining_tools"] == 0:
        return "FINALIZE", "tool_budget_exhausted"
    return "VERIFY", "default_verification"


def verification_progress(state, condition_checks):
    """Use accepted checks and exclusions, ignoring new views and plan rewrites."""
    if "active_target_ids" in state:
        nodes = (state.get("task_dag") or {}).get("nodes", ())
        checks = {(node["kind"], tuple(sorted(node["condition_ids"]))) for node in nodes
                  if node["status"] == "completed"}
        return checks, set(state["active_target_ids"])
    ruled_out = {row["target_id"] for row in condition_checks.values()
                 if row["verdict"] == "rules_out"}
    return set(condition_checks), set(state["allowed_target_ids"]) - ruled_out


def guidance(mode):
    return f"\nState policy mode is {mode}. {_GUIDANCE[mode]}"


def allowed_actions(mode, available):
    return [action for action in available if mode not in ("FINISH", "FINALIZE") or action == "finish"]


def allowed_focus_ids(mode, state):
    if mode != "VERIFY":
        return None
    focus = set(state.get("active_target_ids", state.get("allowed_target_ids", ())))
    nodes = {node["id"]: node for node in (state.get("task_dag") or {}).get("nodes", ())}
    pending = [node for node in nodes.values()
               if node["status"] == "pending" and node["kind"] != "verification"]
    conditions = {condition for node in pending for condition in node["condition_ids"]}

    # An unresolved stage may need the references bound in its prerequisites.
    visited = set()
    while pending:
        node = pending.pop()
        if node["id"] in visited:
            continue
        visited.add(node["id"])
        focus.update(node["bound_object_ids"])
        pending.extend(nodes[parent] for parent in node["depends_on"])

    categories = set()
    references_open = not nodes or "q0" in conditions
    for requirement in state.get("monitor_requirements", ()):
        if requirement["id"] not in conditions:
            continue
        # Viewpoint requirements have no category roles in the Monitor inventory.
        references_open = references_open or requirement["condition"].startswith("viewpoint:")
        for role_name in ("target_role", "reference_role"):
            role = requirement.get(role_name) or {}
            categories.update(role.get("categories", [role.get("category", "")]))

    categories = {retrieval_category(category) for category in categories if category}
    for binding in state.get("reference_category_bindings", ()):
        if references_open or retrieval_category(binding["category"]) in categories:
            focus.update(row["id"] for row in binding["candidates"])
    return sorted(focus)
