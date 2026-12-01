"""Condition records used by plain ReAct in the paper ablation."""

from eviground.api.response_schemas import array, enum, obj
from eviground.grounding.settings import evidence_inventory


class FinishNeedsEvidence(ValueError):
    """A non-null finish needs further verification."""


def condition_requirements(query, parsed):
    rows = [{"source_quote": query, "condition": "verify complete original description"},
            *evidence_inventory(query, parsed)["items"]]
    return [{"id": f"q{i}", **row} for i, row in enumerate(rows)]


def condition_check_schema(requirements, allowed, evidence_ids):
    return array(obj({
        "condition_id": enum(*(row["id"] for row in requirements)),
        "target_id": {"type": "integer", "enum": allowed},
        "evidence_id": enum(*sorted(evidence_ids)),
        "verdict": enum("supports", "rules_out"),
    }))


def update_condition_checks(checks, proposed, requirements, allowed, evidence_objects):
    known_conditions = {row["id"] for row in requirements}
    updates = {}
    for row in proposed:
        condition, target, evidence, verdict = (
            row["condition_id"], row["target_id"], row["evidence_id"], row["verdict"],
        )
        pair = condition, target
        if (condition not in known_conditions or target not in allowed
                or target not in evidence_objects.get(evidence, ())
                or verdict not in ("supports", "rules_out") or pair in updates):
            raise ValueError("Condition checks must use known conditions, targets and evidence covering those targets")
        updates[pair] = row
    checks.update(updates)


def verify_remaining_candidate(action, checks, requirements, allowed):
    target = action["predicted_id"]
    if target is None:
        return
    if any(checks.get((row["id"], target), {}).get("verdict") != "supports" for row in requirements):
        raise FinishNeedsEvidence("Verify every registered condition for the proposed target")
    ruled_out = {other for (_, other), row in checks.items() if row["verdict"] == "rules_out"}
    if set(allowed) - ruled_out != {target}:
        raise FinishNeedsEvidence("Use condition-specific evidence to rule out the remaining rival targets")


def monitor_progress(plan):
    """Ignore rephrasing and cosmetic graph edits when measuring progress."""
    return {
        (node["kind"], tuple(sorted(node["condition_ids"])), tuple(sorted(node["bound_object_ids"])),
         tuple(sorted(node["excluded_target_ids"])))
        for node in (plan or {}).get("nodes", []) if node["status"] == "completed"
    }
