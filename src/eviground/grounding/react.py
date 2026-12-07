"""A bounded visual ReAct trajectory, using predicted categories and measured geometry."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from eviground.categories.hypotheses import CATEGORY_INSTRUCTIONS
from eviground.categories.retrieval import distance_pair_metrics
from eviground.api.client import APIError, chat, image_part, parse_json_object
from eviground.grounding.bindings import matching_hypotheses
from eviground.geometry.measurements import frame_coordinates, precision_evidence
from eviground.api.response_schemas import (
    obj,
    array,
    enum,
    nullable,
    TEXT,
    REASON,
    schema_kwargs,
)
from eviground.grounding.settings import (
    dag_monitor_enabled, dag_repair_limit, evidence_policy, settings,
    policy_mode, successful_tool_budget_enabled, decision_max_tokens,
    dialogue_history_enabled, dag_wire_format, action_no_repeat_enabled,
    paper_ablation_enabled, max_decision_rounds, stagnation_rounds,
    state_verify_stagnation_rounds, explicit_dag_revision_reason,
)
from eviground.grounding.annealing import policy_state
from eviground.grounding.paper_decision import (
    FinishNeedsEvidence, condition_requirements, condition_check_schema, update_condition_checks,
    verify_remaining_candidate, monitor_progress,
)

INSTRUCTIONS = "Locate the object described by the original utterance. You control evidence acquisition.\nRead the scene, compare the plausible target instances, and request the next observation that can\ndistinguish them. Then reconsider the alternatives using the returned evidence. There is no fixed\nsequence of tools. Every request and final choice must be grounded in the original description.\n\nActions:\n- inspect: render 1-12 focus_ids in panels of at most 6, including targets AND references. Use isolated to compare\n  category, shape, texture or color without contamination. Use scene to see their physical context.\n  Choose azimuth_deg in [0,360) and elevation_deg in [10,75] to expose the unresolved property.\n  Null camera angles use the tool's documented defaults: azimuth=315, elevation=30 degrees.\n  Isolated tiles have separate cameras and scales; their placement/size is not a spatial relation.\n- measure: supply focus_ids for the objects to compare. Returns measured dimensions, pair distances,\n  overlap and sorted size orders. For observer-relative order supply frame: origin_ids=[] means room\n  center, otherwise the mean center of those instances; facing_ids defines the group being faced.\n  For 'from A facing B', origin_ids is A and facing_ids is B. For 'room center facing B', use\n  origin_ids=[] and facing_ids=B. An object being faced is NOT the observer origin. For 'looking\n  at both targets', use the visually bound target group as facing_ids. Never use identical origin\n  and facing groups. Without a directional clause use frame=null; distances need no observer frame.\n  Both groups must follow the description and visible layout. Use frame=null for other measurements.\n  The returned selected_observer_frame is conditional on YOUR chosen groups. Bind the described\n  references and comparison group first. Include all plausible comparison members, not just a guess.\n  Measurements are observations, not proof that a reference/category interpretation is correct.\n- finish: choose one allowed_target_id, or null if essential evidence is unavailable. Give compact\n  evidence, name the actual reference IDs, and state unresolved assumptions. Return one final choice.\n\nUse inspect when category alternatives, a reference's color, an object's visible part or facing\ndirection are unresolved. Use measure when distance, support, height, order or grouping separates\nthe plausible objects. Inspect references as needed; a convenient reference ID is not a bound noun.\nPrefer a discriminating observation to repeating an unchanged view or merely confirming a guess.\nAll clauses must refer to a compatible assignment of target and reference instances. Keep negation,\nthe exact comparison group, and noun attachment. The original utterance outranks the parser summary.\nClassifier ranks are fallible priors. A rank-2 category can win with visible support; rank-1 gets\npreference only if the remaining evidence is comparable. Never use image left as speaker left.\ngap_from_top1 is the difference between uncalibrated classifier scores, NOT a probability. Within\none instance, a small gap denotes a closer classifier alternative than a large gap. It does not\nestablish the category, and should not be compared using a probability cutoff.\nTop-5 recall expands the pool; it does not make all five names true. Before choosing an alternative-only\ntarget category, inspect that instance and plausible primary-category rivals. Geometry alone cannot\nturn a monitor stand into a monitor, or a toilet into a stool. A finish without that inspection is\ndeferred while a tool call remains. Check reference categories and their qualifiers independently;\ndo not select whichever door, desk or shelf happens to make a convenient distance minimum.\nFor a nested relation such as an object ON a desk, first bind the object to its actual support desk\nusing overlap and vertical surface gap; only then compare targets relative to that SAME desk.\nPreserve every clause: color, visible part, group, negation and relative order cannot be replaced by\nnearest, largest or highest. If one clause distinguishes the current best two candidates, acquire\nevidence for that clause before finishing. State what distinguishes the winner from its best rival.\nWhen no observer is given, explicitly state any assumed frame; do not reverse numeric order to\nsupport a preferred ID. AABB dimensions alone do not identify the head or foot of a bed.\nAn unobserved attribute stays unknown. Return the best supported target despite minor uncertainty,\nbut do not invent appearance, references or evidence. Unknown does not eliminate an alternative.\n\nKeep reason within 60 words, evidence within 4 entries, and each observation within 35 words.\nEvery evidence source_quote must be the COMPLETE original description verbatim. For inspect or\nmeasure, use predicted_id=null and evidence=[]. For inspect and finish use frame=null. For finish use\nfocus_ids=[], context=null, azimuth_deg=null and elevation_deg=null. Return a single top-level JSON\nOBJECT with the schema keys, never an array containing an object.\n"


INSTRUCTIONS += "\nWhen provided, proposal_detection_score is the separate Mask3D detection ranking score, not the Top-5 category fusion score or a calibrated probability. Very weak detections can be fragmented, merged or spurious geometry. Weigh detection reliability alongside appearance and layout; keep low-score objects eligible when the description and visible evidence support them. Do not count overlapping fragments as distinct physical members of an ordinal group.\n"


def planner_instructions(policy):
    """Remove unavailable actions and their requirements from ablation prompts."""
    text = INSTRUCTIONS
    for name, following in (("inspect", "measure"), ("measure", "finish")):
        if not policy[name]:
            start, end = text.index(f"- {name}:"), text.index(f"- {following}:")
            text = text[:start] + text[end:]
    if not policy["category_inspection_required"]:
        start = text.index("Before choosing an alternative-only")
        end = text.index("Check reference categories", start)
        text = text[:start] + text[end:]
    if not (policy["inspect"] and policy["measure"]):
        start = text.index("Use inspect when category alternatives")
        end = text.index("All clauses must refer", start)
        guide = "Use only the available actions and evidence. "
        if policy["inspect"]:
            guide += "Use inspect to resolve visible properties and reference bindings.\n"
        elif policy["measure"]:
            guide += "Use measure to resolve distances, support, height and conditional order.\n"
        else:
            guide += "Choose finish using the initial views and basic box geometry.\n"
            text = text.replace("acquire\nevidence for that clause before finishing",
                                "compare\nthat clause using the available evidence before finishing")
        text = text[:start] + guide + text[end:]
    return text


def observer_frame(frame, objects, selected):
    groups = (frame.get("origin_ids"), frame.get("facing_ids"))
    known = {o["bbox_id"] for o in objects}
    if any(
        (
            not isinstance(group, list)
            or len(set(group)) != len(group)
            or any((type(i) is not int or i not in known for i in group))
            for group in groups
        )
    ):
        raise ValueError(
            "Observer frame needs distinct known origin_ids and facing_ids"
        )
    origin_ids, facing_ids = groups
    if not facing_ids:
        raise ValueError("Observer frame needs a nonempty facing group")
    boxes = np.array([o["bbox_3d"] for o in objects], float)
    room_center = (
        (boxes[:, :3] - boxes[:, 3:] / 2).min(0)
        + (boxes[:, :3] + boxes[:, 3:] / 2).max(0)
    ) / 2
    origin = (
        np.mean(
            [o["bbox_3d"][:3] for o in objects if o["bbox_id"] in origin_ids], axis=0
        )
        if origin_ids
        else room_center
    )
    facing = np.mean(
        [o["bbox_3d"][:3] for o in objects if o["bbox_id"] in facing_ids], axis=0
    )
    result = frame_coordinates(origin, facing, selected)
    if result is None:
        raise ValueError(
            "Observer origin and facing group coincide; choose a supported frame"
        )
    result.update(
        origin_ids=origin_ids,
        facing_ids=facing_ids,
        assumption="model-selected origin and facing groups; verify against the original description",
    )
    return result


def measure(focus_ids, objects, parsed, candidates, query, frame=None):
    selected = [o for o in objects if o["bbox_id"] in focus_ids]
    rows, pairs = ([], [])
    for item in selected:
        x, y, z, dx, dy, dz = map(float, item["bbox_3d"])
        rows.append(
            {
                "id": item["bbox_id"],
                "center_xyz_m": [x, y, z],
                "extent_xyz_m": [dx, dy, dz],
                "observed_box_volume_m3": dx * dy * dz,
                "observed_footprint_m2": dx * dy,
                "bottom_z_m": z - dz / 2,
                "top_z_m": z + dz / 2,
            }
        )
        for reference in selected:
            if item["bbox_id"] == reference["bbox_id"]:
                continue
            box, ref = (
                np.asarray(item["bbox_3d"], float),
                np.asarray(reference["bbox_3d"], float),
            )
            overlap = np.maximum(
                0,
                np.minimum(box[:2] + box[3:5] / 2, ref[:2] + ref[3:5] / 2)
                - np.maximum(box[:2] - box[3:5] / 2, ref[:2] - ref[3:5] / 2),
            )
            distances = distance_pair_metrics(reference, item)
            pairs.append(
                {
                    "object_id": item["bbox_id"],
                    "reference_id": reference["bbox_id"],
                    "delta_xyz_m": [round(float(v), 4) for v in box[:3] - ref[:3]],
                    "xy_center_m": round(distances["horizontal_center"], 4),
                    "xy_box_gap_m": round(distances["horizontal_gap"], 4),
                    "center_3d_m": round(distances["center"], 4),
                    "box_gap_3d_m": round(distances["aabb_gap"], 4),
                    "bottom_minus_reference_top_m": round(
                        float(box[2] - box[5] / 2 - ref[2] - ref[5] / 2), 4
                    ),
                    "xy_overlap_fraction": round(
                        float(np.prod(overlap) / np.prod(box[3:5])), 4
                    ),
                }
            )
    selected_frame, frame_error = (None, None)
    if frame is not None:
        try:
            selected_frame = observer_frame(frame, objects, selected)
        except ValueError as exc:
            frame_error = str(exc)
    orders = {
        key
        + "_ascending": [
            [row["id"], row[key]]
            for row in sorted(rows, key=lambda r: (r[key], r["id"]))
        ]
        for key in (
            "bottom_z_m",
            "top_z_m",
            "observed_box_volume_m3",
            "observed_footprint_m2",
        )
    }
    # Keep global room coordinates, but return only the requested comparison
    # participants. Unrequested reference frames can otherwise dominate context.
    focus_set = set(focus_ids)
    conditional_frames = []
    for row in precision_evidence(query, parsed, objects, candidates)["observer_frames"]:
        if row.get("reference_id", row.get("origin_id")) in focus_set:
            conditional_frames.append({
                **row,
                "rows_left_to_right": [r for r in row["rows_left_to_right"] if r[0] in focus_set],
            })
    return {
        "tool": "measure",
        "objects": rows,
        "directed_pair_measurements": pairs,
        "sorted_object_orders": orders,
        "selected_observer_frame": selected_frame,
        "observer_frame_error": frame_error,
        "conditional_observer_frames": conditional_frames,
        "policy": "Observed geometry; comparison pools and frames require language/visual binding.",
    }


OBSERVATION_REFERENCE_INSTRUCTIONS = (
    '\nIn observations, a field {"same_as":"observation_N"} has exactly '
    'the same full value as that field in the earlier observation_N. '
    'Resolve that reference before using the evidence. Each observation '
    'keeps its own evidence_id, frame and Monitor stage. A view field '
    '{"same_as_view":["observation_N",V]} equals that same field in '
    'observation_N.views[V] (zero-based view index).\n'
)

HISTORY_REFERENCE_INSTRUCTIONS = (
    '\nIn previous_actions, a monitor field {"same_as_action":N} has exactly '
    'the same full value as that monitor field in previous_actions[N] '
    '(zero-based index). Resolve the reference when reading history. '
    'A monitor field {"same_as_task_dag":K} has exactly the value of '
    'task_dag[K]. task_dag is the complete current accepted plan.\n'
)


TABLE_INSTRUCTIONS = (
    '\nAn object array encoded as {"columns":[...],"rows":[[...],...]} '
    'contains one object per row: pair each column name with that row value. '
    'Merge any table constants into EVERY row. This encoding may be nested; '
    'preserve all values and row order. A table missing entry [R,[C,...]] '
    'means omit those column indices from row R (zero-based); it is not null. '
    'For a field in nested_columns, each cell is itself rows using that shared '
    'column list, so nested field names are written once. '
    'view_image_indices, when present, maps each views entry to its zero-based '
    'image part in this user message. Reused indices have identical image bytes.\n'
)


def compact_prompt_tables(value):
    """Losslessly encode homogeneous object arrays when the JSON is shorter."""
    if isinstance(value, dict):
        return {key: compact_prompt_tables(child) for key, child in value.items()}
    if not isinstance(value, list):
        return value
    rows = [compact_prompt_tables(child) for child in value]
    if len(rows) < 2 or not all(isinstance(row, dict) for row in rows):
        return rows
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        return rows
    def encoded(item):
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    table = {"columns": columns, "rows": [[row.get(key) for key in columns] for row in rows]}
    missing = [[i, [j for j, key in enumerate(columns) if key not in row]]
               for i, row in enumerate(rows) if any(key not in row for key in columns)]
    if missing:
        table["missing"] = missing
    constants = {key: rows[0][key] for key in columns
                 if key in rows[0] and all(key in row and encoded(row[key]) == encoded(rows[0][key])
                                           for row in rows)}
    variable_columns = [key for key in columns if key not in constants]
    factored = {"columns": variable_columns,
                "rows": [[row.get(key) for key in variable_columns] for row in rows],
                "constants": constants}
    if missing:
        factored["missing"] = [[i, [j for j, key in enumerate(variable_columns) if key not in rows[i]]]
                               for i, _ in missing]
    for candidate in (table, factored):
        for index, key in enumerate(candidate["columns"]):
            cells = [row[index] for row in candidate["rows"]]
            if (all(isinstance(cell, dict) and set(cell) == {"columns", "rows"} for cell in cells)
                    and all(cell["columns"] == cells[0]["columns"] for cell in cells)):
                candidate.setdefault("nested_columns", {})[key] = cells[0]["columns"]
                for row, cell in zip(candidate["rows"], cells):
                    row[index] = cell["rows"]
    return min((rows, table, factored), key=lambda item: len(encoded(item)))


def evidence_image_parts(views):
    """Send byte-identical images once, keeping every view's image association."""
    parts, indices, seen = [], [], {}
    for view in views:
        part = image_part(view["image"])
        identity = json.dumps(part, sort_keys=True)
        if identity not in seen:
            seen[identity] = len(parts)
            parts.append(part)
        indices.append(seen[identity])
    return parts, indices


def compact_state(state, monitor=None):
    """Encode repeated evidence and history fields without changing their values."""
    def table(rows):
        if not rows:
            return rows
        columns = list(rows[0])
        if any(list(row) != columns for row in rows):
            return rows
        return {"columns": columns, "rows": [[row[column] for column in columns] for row in rows]}

    result = {**state, "observations": []}
    if monitor is not None:
        result["task_dag"] = monitor.encode(state.get("task_dag"))
        result["previous_actions"] = [
            {**action, "monitor": monitor.encode(action["monitor"])}
            if "monitor" in action else dict(action)
            for action in state.get("previous_actions", [])
        ]
    if "previous_actions" in result:
        history_values = {}
        history = []
        for index, action in enumerate(result["previous_actions"]):
            action = dict(action)
            if isinstance(action.get("monitor"), dict):
                action["monitor"] = dict(action["monitor"])
                for key in ("nodes", "verification", "requirement_nodes", "node_updates"):
                    if key not in action["monitor"]:
                        continue
                    encoded = json.dumps(action["monitor"][key], separators=(",", ":"))
                    identity = (key, encoded)
                    if (key in (result.get("task_dag") or {}) and
                            action["monitor"][key] == result["task_dag"][key]):
                        reference = {"same_as_task_dag": key}
                    elif identity in history_values:
                        reference = {"same_as_action": history_values[identity]}
                    else:
                        history_values[identity] = index
                        continue
                    if len(json.dumps(reference, separators=(",", ":"))) < len(encoded):
                        action["monitor"][key] = reference
            history.append(action)
        result["previous_actions"] = history
    if "monitor_requirements" in state:
        result["monitor_requirements"] = [
            {("prerequisite_descriptions" if key == "dependencies" else key): value
             for key, value in requirement.items()}
            for requirement in state["monitor_requirements"]
        ]
    if "objects" in state:
        result["objects"] = compact_prompt_tables(state["objects"])
    measured_fields = ("objects", "directed_pair_measurements", "sorted_object_orders",
                       "conditional_observer_frames")
    measured_values = {}
    view_values = {}
    for observation in state["observations"]:
        observation = dict(observation)
        pairs = observation.get("directed_pair_measurements")
        if pairs:
            observation["directed_pair_measurements"] = table(pairs)
        if "objects" in observation:
            observation["objects"] = table(observation["objects"])
        if observation.get("tool") == "measure" and observation.get("evidence_id"):
            for key in measured_fields:
                if key not in observation:
                    continue
                encoded = json.dumps(observation[key], separators=(",", ":"))
                if len(encoded) <= 120:
                    continue
                identity = (key, encoded)
                if identity in measured_values:
                    observation[key] = {"same_as": measured_values[identity]}
                else:
                    measured_values[identity] = observation["evidence_id"]
        if observation.get("evidence_id") and observation.get("views"):
            observation["views"] = [dict(view) for view in observation["views"]]
            for view_index, view in enumerate(observation["views"]):
                for key, value in view.items():
                    encoded = json.dumps(value, separators=(",", ":"))
                    identity = (key, encoded)
                    if identity in view_values:
                        reference = {"same_as_view": view_values[identity]}
                        if len(json.dumps(reference, separators=(",", ":"))) < len(encoded):
                            view[key] = reference
                    else:
                        view_values[identity] = [observation["evidence_id"], view_index]
        result["observations"].append(observation)
    return result


def evidence_action_key(action):
    """Identify the observation, independently of reasoning or DAG bookkeeping."""
    key = {"action": action["action"], "focus_ids": sorted(action["focus_ids"])}
    if action["action"] == "inspect":
        key["context"] = action["context"]
        for name, default in (("azimuth_deg", 315), ("elevation_deg", 30)):
            value = float(action[name] if action.get(name) is not None else default)
            # Floating-point tails do not produce a new camera observation.
            key[name] = round(value, 6) if value else 0.0
    else:
        frame = action.get("frame")
        key["frame"] = {name: sorted(frame[name]) for name in ("origin_ids", "facing_ids")} if frame is not None else None
    return key


def constrained_delta_monitor_schema(schema, action, shared, selected=False, pending_node_ids=()):
    """Compile existing action/stage invariants without supplying node states."""
    def reuse(node, original):
        # The textual contract must not repeat the entire DAG per action branch.
        if node == original and len(json.dumps(node)) > 120:
            name = next((k for k, value in shared.items() if value == node), None)
            if name is None:
                name = "monitor_part_" + str(len(shared))
                shared[name] = node
            return {"$ref": "#/$defs/" + name}
        for name, child in node.get("properties", {}).items():
            if name in original.get("properties", {}):
                node["properties"][name] = reuse(child, original["properties"][name])
        if isinstance(node.get("items"), dict) and isinstance(original.get("items"), dict):
            node["items"] = reuse(node["items"], original["items"])
        for key in ("anyOf", "prefixItems"):
            for i in range(min(len(node.get(key, [])), len(original.get(key, [])))):
                node[key][i] = reuse(node[key][i], original[key][i])
        return node

    result = json.loads(json.dumps(schema))
    delta, replacement = result["anyOf"]
    p = delta["properties"]
    full = replacement["properties"]["replace_plan"]["properties"]
    # Keep arbitrary replacement ID/edge order, but mask the runtime-invalid
    # self-dependency observed in a real replacement proposal.
    for task in full["nodes"]["items"]["anyOf"]:
        ids = task["properties"]["id"]["enum"]
        task["allOf"] = [*task.get("allOf", []), {"anyOf": [{"properties": {
            "id": enum(node_id),
            "depends_on": array(enum(*(other for other in ids if other != node_id))),
        }} for node_id in ids]}]
    if action != "finish":
        ids = [i for i in p["current_node_id"]["enum"] if i != "n11"]
        p["current_node_id"] = enum(*ids)
        full["current_node_id"]["enum"].remove("n11")
        variants = []
        for current in ids:
            branch = json.loads(json.dumps(delta))
            fields = branch["properties"]
            fields["current_node_id"] = enum(current)
            updates = fields["node_updates"]["items"]["anyOf"]
            other_ids = [node_id for node_id in ids if node_id != current]
            if other_ids:
                updates[1]["properties"]["id"] = enum(*other_ids)
            else:
                fields["node_updates"]["items"] = updates[0]
            variants.append(reuse(branch, delta))
        # The unchanged current task stays in the controller's accepted DAG.
        return {"anyOf": [*variants, reuse(replacement, schema["anyOf"][1])]}
    p["current_node_id"] = enum("n11")
    full["current_node_id"] = enum("n11")
    if selected:
        # Every pending task still needs an explicit supported completion.
        completed = json.loads(json.dumps(p["node_updates"]["items"]["anyOf"][1]))
        checkpoints = []
        for node_id in sorted(pending_node_ids, key=lambda node_id: node_id != "n11"):
            checkpoint = json.loads(json.dumps(completed))
            checkpoint["properties"]["id"] = enum(node_id)
            checkpoints.append(checkpoint)
        p["node_updates"].update(items=completed, minItems=len(checkpoints))
        if checkpoints:
            p["node_updates"]["prefixItems"] = checkpoints
        p["reopen_node_ids"]["maxItems"] = 0
        full["nodes"]["items"] = full["nodes"]["items"]["anyOf"][1]
        full["verification"] = full["verification"]["anyOf"][1]
        full["reopen_node_ids"]["maxItems"] = 0
    return reuse(result, schema)


def constrained_initial_monitor_schema(schema):
    """Encode any initial DAG in topological ID order, within one generation."""
    original = schema["properties"]
    definitions = {"initial_task_base": original["nodes"]["items"],
                   "initial_verification_base": original["verification"]}
    choices = []
    maximum = original["nodes"]["maxItems"]
    for index in range(maximum):
        dependencies = ({"type": "array", "maxItems": 0} if index == 0 else
                        {**array(enum(*(f"n{i}" for i in range(index)))), "maxItems": index})
        definitions[f"initial_task_{index}"] = {"allOf": [
            {"$ref": "#/$defs/initial_task_base"},
            {"properties": {"id": enum(f"n{index}"), "depends_on": dependencies}}]}
    for count in range(1, maximum + 1):
        node_ids = [f"n{i}" for i in range(count)]
        branch = json.loads(json.dumps(schema))
        fields = branch["properties"]
        fields["nodes"] = {"type": "array", "minItems": count, "maxItems": count,
                           "prefixItems": [{"$ref": f"#/$defs/initial_task_{i}"}
                                           for i in range(count)], "items": False}
        definitions[f"initial_verification_{count}"] = {"allOf": [
            {"$ref": "#/$defs/initial_verification_base"},
            {"properties": {"depends_on": {"enum": [node_ids]}}}]}
        fields["verification"] = {"$ref": f"#/$defs/initial_verification_{count}"}
        fields["current_node_id"] = enum(*node_ids, "n11")
        fields["reopen_node_ids"]["maxItems"] = 0
        definitions[f"initial_assignment_{count}"] = {
            **array(enum(*node_ids, "n11")), "minItems": 1, "maxItems": count + 1}
        fields["requirement_nodes"]["properties"] = {
            key: {"$ref": f"#/$defs/initial_assignment_{count}"}
            for key in fields["requirement_nodes"]["properties"]}
        choices.append(branch)
    return {"anyOf": choices}, definitions


def constrained_action_schema(schema, available, pending_node_ids=(), allowed_focus_ids=None):
    """Make action-specific field requirements executable for small models."""
    variants = []
    monitor = schema["properties"].get("monitor")
    definitions = {**schema.get("$defs", {}), **({"monitor": monitor} if monitor is not None else {})}
    delta = (monitor is not None and "anyOf" in monitor
             and "node_updates" in monitor["anyOf"][0].get("properties", {}))
    shared = {}
    if delta:
        definitions = {}
    for action in available:
        variant = json.loads(json.dumps(schema))
        variant.pop("$defs", None)
        p = variant["properties"]
        if monitor is not None:
            # Delta chooses its action branch before emitting compatible states.
            name = "monitor"
            if delta:
                name = "monitor_finish" if action == "finish" else "monitor_tool"
                if name not in definitions:
                    definitions[name] = constrained_delta_monitor_schema(monitor, action, shared)
            variant["properties"] = p = {
                "monitor": {"$ref": "#/$defs/" + name},
                **{key: value for key, value in p.items() if key != "monitor"},
            }
            variant["required"] = ["monitor"] + [
                key for key in variant["required"] if key != "monitor"
            ]
            if delta:
                variant["properties"] = p = {
                    "action": p["action"], "predicted_id": p["predicted_id"],
                    **{key: value for key, value in p.items()
                       if key not in ("action", "predicted_id")},
                }
                variant["required"] = ["action", "predicted_id"] + [
                    key for key in variant["required"] if key not in ("action", "predicted_id")]
        # Explain the acquired evidence before committing to another tool or ID.
        if "reason" in p:
            variant["properties"] = p = {
                "reason": p["reason"], "action": p["action"], "predicted_id": p["predicted_id"],
                **{key: value for key, value in p.items() if key not in ("reason", "action", "predicted_id")},
            }
            variant["required"] = ["reason", "action", "predicted_id"] + [
                key for key in variant["required"] if key not in ("reason", "action", "predicted_id")]
        p["action"] = enum(action)
        if action == "finish":
            p["focus_ids"]["maxItems"] = 0
            for key in ("context", "azimuth_deg", "elevation_deg", "frame"):
                p[key] = {"type": "null"}
            abstention = json.loads(json.dumps(variant))
            abstention["properties"]["predicted_id"] = {"type": "null"}
            if monitor is not None:
                abstention["properties"]["unresolved"]["minItems"] = 1
                abstention["properties"]["unresolved"]["items"] = REASON
            variants.append(abstention)
            allowed = [i for i in p["predicted_id"]["enum"] if i is not None]
            if not allowed:
                continue
            p["predicted_id"] = {"type": "integer", "enum": allowed}
            p["evidence"]["minItems"] = 1
            p["evidence"]["items"]["properties"]["object_ids"]["minItems"] = 1
            if delta:
                definitions["monitor_finish_target"] = constrained_delta_monitor_schema(
                    monitor, action, shared, selected=True, pending_node_ids=pending_node_ids)
                p["monitor"] = {"$ref": "#/$defs/monitor_finish_target"}
                p["unresolved"]["maxItems"] = 0
        else:
            p["focus_ids"]["minItems"] = 1
            if allowed_focus_ids is not None:
                p["focus_ids"]["items"]["enum"] = list(allowed_focus_ids)
                if action == "measure":
                    for group in p["frame"]["anyOf"][0]["properties"].values():
                        group["items"]["enum"] = list(allowed_focus_ids)
            p["predicted_id"] = {"type": "null"}
            p["evidence"]["maxItems"] = 0
            if action == "inspect":
                p["context"] = enum("scene", "isolated")
                p["frame"] = {"type": "null"}
            else:
                for key in ("context", "azimuth_deg", "elevation_deg"):
                    p[key] = {"type": "null"}
        variants.append(variant)
    result = {"anyOf": variants}
    if monitor is not None:
        result["$defs"] = {**definitions, **shared}
    return result


def state_policy_rejection(action, step, mode, available, focus_ids):
    """Describe violations of the state mask independently of other schema errors."""
    if not isinstance(action, dict) or not isinstance(action.get("action"), str):
        return None
    name = action["action"]
    blocked = {"step": step, "mode": mode, "action": name}
    if name not in available:
        return {**blocked, "reason": "action_not_allowed"}
    if focus_ids is None or name == "finish":
        return None
    frame = action.get("frame")
    groups = [action.get("focus_ids")]
    if name == "measure" and isinstance(frame, dict):
        groups.extend(frame.get(k) for k in ("origin_ids", "facing_ids"))
    outside = sorted({oid for group in groups if isinstance(group, list)
                      for oid in group if type(oid) is int and oid not in focus_ids})
    if outside:
        return {**blocked, "reason": "object_not_allowed", "object_ids": outside}
    return None


def ground(query, parsed, objects, candidates, xyz, rgb, ids, out, calls, trace, limit,
           *, overview=None):
    from eviground.rendering.inspection import render_action
    from eviground.rendering.overview import scene_views, validate_decision
    from eviground.grounding.action_repetition import exclude_acquired_actions

    paper = paper_ablation_enabled()
    shared_limit = max_decision_rounds()
    stagnant_limit = stagnation_rounds() if paper else None
    no_repeat = action_no_repeat_enabled()
    if no_repeat:
        from eviground.api.client import request_options

        if request_options(1, None, True).get("guided_decoding_backend") != "guidance":
            raise ValueError("EVIGROUND_ACTION_NO_REPEAT requires the Guidance decoding backend")

    known = {o["bbox_id"] for o in objects}
    allowed = sorted((o["bbox_id"] for o in candidates))
    policy = evidence_policy()
    available = [name for name in ("inspect", "measure") if policy[name]] + ["finish"]
    tool_limit = limit if len(available) > 1 else 0
    instructions = planner_instructions(policy)
    schema = obj(
        {
            "action": enum(*available),
            "reason": REASON,
            "focus_ids": {**array({"type": "integer", "enum": sorted(known)}), "maxItems": 12 if paper else 8},
            "context": nullable(enum("scene", "isolated")),
            "azimuth_deg": nullable({"type": "number", "minimum": 0, "exclusiveMaximum": 360}),
            "elevation_deg": nullable({"type": "number", "minimum": 10, "maximum": 75}),
            "frame": nullable(
                obj(
                    {
                        "origin_ids": array({"type": "integer", "enum": sorted(known)}),
                        "facing_ids": array({"type": "integer", "enum": sorted(known)}),
                    }
                )
            ),
            "predicted_id": {"type": ["integer", "null"], "enum": allowed + [None]},
            "evidence": array(
                obj(
                    {
                        "source_quote": {"type": "string", "enum": [query]},
                        "object_ids": {**array({"type": "integer", "enum": sorted(known)}),
                                       "minItems": 1, "maxItems": len(known)},
                        "observation": REASON,
                    }
                )
            ),
            "unresolved": array(TEXT),
        }
    )
    from eviground.api.prompts import PLANNER, prompt_profile

    compact = prompt_profile() == "compact"
    dialogue_history = dialogue_history_enabled()
    if dialogue_history and not compact:
        raise ValueError("EVIGROUND_DIALOGUE_HISTORY requires the compact prompt profile")
    monitor = None
    if dag_monitor_enabled():
        from eviground.grounding.dag_monitor import (
            DagMonitor, INSTRUCTIONS as MONITOR_INSTRUCTIONS, COMPACT_INSTRUCTIONS,
        )

        monitor = DagMonitor(query, parsed, known, allowed, available)
        schema["properties"]["monitor"] = monitor.schema(compact=compact)
        schema["required"].append("monitor")
        instructions += MONITOR_INSTRUCTIONS
    plain_conditions = condition_requirements(query, parsed) if paper and monitor is None else None
    if compact:
        instructions = PLANNER + "\nAvailable actions: " + ", ".join(available)
        instructions += "\nEvidence policy: " + json.dumps(policy)
        schema["properties"]["evidence"]["maxItems"] = 4
        if monitor is not None:
            instructions += COMPACT_INSTRUCTIONS
            # One missing-condition entry per registered requirement is enough;
            # an unbounded repeated clause has exhausted real model outputs.
            schema["properties"]["unresolved"]["maxItems"] = len(monitor.requirements)
    if monitor is not None and explicit_dag_revision_reason():
        instructions += (
            '\nAlways fill monitor.revision_reason with a brief nonempty statement, including '
            'the first action and when no part of the DAG changes. Use "Initial plan" for a '
            'new plan or "No DAG change" when the DAG is unchanged. Never use an empty string.'
        )
    if plain_conditions is not None:
        schema["required"].append("condition_checks")
        instructions += (
            "\nRecord new condition_checks after reading the evidence. Each updates the verdict for one "
            "condition_id and target_id and cites an evidence_id covering that target. Use supports or "
            "rules_out only when the cited evidence supports that judgment. Keep uncertain conditions "
            "unresolved. Before a non-null finish, evidence must support every condition for the chosen "
            "target and rule out each plausible rival. If unsure, seek evidence or return null."
        )
    delta_wire = dag_wire_format() == "delta"
    if delta_wire and (not compact or monitor is None):
        raise ValueError("Delta DAG wire format requires compact prompts and the DAG Monitor")
    progress_record = "condition checks" if plain_conditions is not None else "DAG"
    instructions += ("\nActions in unavailable_evidence_actions have already produced observations. "
                     f"Use those results to update the {progress_record}; do not request them again. "
                     "Reordering IDs or changing reason/monitor does not create new evidence. "
                     "Choose a different useful object group, context, camera or observer frame, "
                     "or finish only when the original verification rules are satisfied.")
    timings = trace.setdefault("stage_timings_s", {})
    render_started = perf_counter()
    try:
        if overview is None:
            overview = (scene_views(parsed, objects, candidates, xyz, rgb, ids, out, shared_initial_view=True)
                        if paper else scene_views(parsed, objects, candidates, xyz, rgb, ids, out))
    finally:
        timings["initial_render"] = perf_counter() - render_started
    trace["rendered_panel_count"] = len(overview)
    trace["rendered_image_count"] = len(overview)
    trace["rendered_file_count"] = len(overview)
    views = [overview[0], overview[-1]]
    basic = precision_evidence(query, parsed, objects, candidates)["objects"]
    by_id = {o["bbox_id"]: o for o in objects}
    for row in basic:
        for key in ("category_source", "category_score_type"):
            if key in by_id[row["id"]]:
                row[key] = by_id[row["id"]][key]
        row["category_hypotheses"] = [
            {
                "category": h["category"],
                "rank": h["rank"],
                **({"score": h["score"]} if "score" in h else {}),
                "gap_from_top1": round(h["gap_from_top1"], 4),
            }
            for h in by_id[row["id"]].get("category_hypotheses", [])
        ]
    payload = {
        "description": query,
        "allowed_target_ids": allowed,
        "objects": basic,
        "parsed_target_categories": parsed.get("Target", []),
        "parsed_reference_categories": parsed.get("Anchor", []),
        "category_policy": "Target pool and class ranks come only from the classifier; parser bindings are hypotheses.",
        "view_policy": "Initial overview and top-down view are inspection cameras, not a speaker frame.",
    }
    visual_ids = parsed.get("candidate_generation", {}).get("visual_addition_ids")
    if visual_ids:
        payload["visual_candidate_ids"] = visual_ids
        payload["category_policy"] = (
            "The target pool includes visually retrieved IDs. Their classifier ranks may "
            "not match the query. Verify their target category and other conditions in the views."
        )
    payload["target_category_bindings"] = [
        {
            "id": o["bbox_id"],
            "matched_ranks": [
                h["rank"] for h in matching_hypotheses(parsed.get("Target", []), o)
            ],
        }
        for o in candidates
    ]
    payload["reference_category_bindings"] = [
        {
            "category": name,
            "candidates": [
                {
                    "id": o["bbox_id"],
                    "matched_ranks": [
                        h["rank"] for h in matching_hypotheses([name], o)
                    ],
                }
                for o in objects
                if matching_hypotheses([name], o)
            ],
        }
        for name in parsed.get("Anchor", [])
    ]
    observations, actions, signatures, inspected = ([], [], set(), set())
    invalid_focus_groups = set()
    dialogue, sent_views, sent_observations = [], 0, 0
    required_inspections = set()
    best_ranks = {
        b["id"]: min(b["matched_ranks"], default=None)
        for b in payload["target_category_bindings"]
    }
    trace.update(
        policy="model-selected inspect/measure observations followed by one final decision",
        interface="multimodal_react",
        planner_input="text_and_scene_images",
        react_initial_input=payload,
        react_actions=actions,
        react_observations=observations,
        react_tool_budget=limit,
        react_available_actions=available,
        react_evidence_policy=policy,
        dialogue_history_enabled=dialogue_history,
        dag_wire_format=dag_wire_format(),
        action_no_repeat=no_repeat,
    )
    if monitor is not None:
        trace.update(policy="model-revised task DAG with monitored dependencies and reversible exclusions",
                     interface="multimodal_react_dag_monitor", dag_monitor_history=monitor.history)
    successful_budget = successful_tool_budget_enabled()
    mode = policy_mode()
    annealing = mode == "linear"
    state_policy = mode == "state"
    trace["policy_mode"] = mode
    if state_policy:
        from eviground.grounding import state_policy as policy_rules

        trace.update(state_policy_history=[], blocked_requests=[],
                     mode_counts=dict.fromkeys(policy_rules.MODES, 0))
        verify_limit = state_verify_stagnation_rounds()
        previous_verification = None
        verification_stagnant = 0
    repair_limit = dag_repair_limit() if successful_budget else 0
    decision_limit = shared_limit or (limit if successful_budget else tool_limit) + repair_limit + 1
    trace["policy_annealing_enabled"] = annealing
    trace["policy_annealing_history"] = []
    tool_calls_used, repair_failures, repair_calls_used = 0, 0, 0
    decision = None
    termination_reason = None
    repair_reason = "DAG validation repair budget exhausted" if monitor is not None else "ReAct validation repair budget exhausted"
    condition_checks = {}
    if paper:
        trace["paper_finish_checks"] = []
        trace["paper_finish_checks_assessable"] = True
        trace["paper_progress"] = []
        trace["react_decision_calls"] = 0
        trace["max_decision_rounds"] = decision_limit
        stagnant = 0
        previous_progress = set()
    if plain_conditions is not None:
        payload["condition_requirements"] = plain_conditions
        evidence_objects = {"initial": known}
    for step in range(decision_limit):
        if observations and (observations[-1].get('error')
                             or observations[-1].get('no_evidence_acquired')
                             or observations[-1].get('tool') == 'finish_check'):
            repair_calls_used += 1
        last_decision = step == decision_limit - 1
        forced_stall = False
        if paper and step:
            progress = (monitor_progress(monitor.plan) if monitor is not None else {
                (*pair, row["verdict"]) for pair, row in condition_checks.items()
            })
            advanced = progress != previous_progress
            previous_progress = progress
            new_evidence = bool(observations and observations[-1].get("tool") in ("render", "measure")
                                and not observations[-1].get("error")
                                and not observations[-1].get("no_evidence_acquired"))
            stagnant = 0 if advanced or new_evidence else stagnant + 1
            trace["paper_progress"].append({"step": step - 1, "new_evidence": new_evidence,
                                            "task_progress": advanced, "consecutive_stagnant": stagnant})
            forced_stall = stagnant >= stagnant_limit
        if paper:
            remaining_tools = decision_limit - step - 1 if len(available) > 1 and not forced_stall else 0
        else:
            remaining_tools = max(0, tool_limit - (tool_calls_used if successful_budget else step))
        finish_only = last_decision or forced_stall or remaining_tools == 0
        state = {
            **payload,
            "unavailable_evidence_actions": [json.loads(item) for item in sorted(signatures)],
            "observations": observations,
            "previous_actions": actions,
            "remaining_tool_calls": remaining_tools,
            "views": [
                {
                    k: v
                    for k, v in view.items()
                    if k
                    in (
                        "kind",
                        "marked_ids",
                        "focus_ids",
                        "context",
                        "azimuth_deg",
                        "elevation_deg",
                        "layout",
                    )
                }
                for view in views
            ],
        }
        if monitor is not None:
            state.update(monitor.context(observations))
            state["required_inspection_ids"] = sorted(required_inspections - inspected)
        if plain_conditions is not None:
            state["condition_checks"] = list(condition_checks.values())
        if successful_budget and not paper:
            state["remaining_plan_repairs"] = max(0, repair_limit - repair_failures)
        round_instructions = instructions if compact else instructions + CATEGORY_INSTRUCTIONS
        if no_repeat:
            round_instructions += "\nUse whole-degree camera angles or null; fractional changes do not supply a new observation."
        if annealing:
            guidance = policy_state(step, decision_limit, remaining_tools, finish_only)
            state["policy_annealing"] = guidance
            trace["policy_annealing_history"].append({"step": step, **guidance})
            round_instructions += (
                "\nRound-aware policy constraint: follow policy_annealing in the "
                "controller feedback; sampling temperature is unchanged." if compact else
                "\nRound-aware policy constraint (sampling temperature is unchanged): "
                + guidance["guidance"] + " " + guidance["correction_policy"])
            if paper and compact:
                round_instructions += "\n" + guidance["guidance"] + " " + guidance["correction_policy"]
        elif state_policy:
            feature_state = state
            if policy["category_inspection_required"]:
                alternative_ids = {oid for oid in state.get("active_target_ids", allowed)
                                   if best_ranks.get(oid) in (2, 3, 4, 5)}
                feature_state = {**state, "required_inspection_ids":
                                 sorted((required_inspections | alternative_ids) - inspected)}
            feats = policy_rules.features(feature_state, monitor, step, decision_limit,
                                          0 if finish_only else remaining_tools, stagnant if paper else 0)
            mode_name, trigger = policy_rules.choose(feats)
            if verify_limit is not None:
                if mode_name != "VERIFY" or finish_only:
                    previous_verification, verification_stagnant = None, 0
                else:
                    current = policy_rules.verification_progress(state, condition_checks)
                    if previous_verification is not None:
                        checks, targets = current
                        old_checks, old_targets = previous_verification
                        advanced = bool(checks - old_checks) or targets < old_targets
                        verification_stagnant = 0 if advanced else verification_stagnant + 1
                    previous_verification = current
                    if verification_stagnant >= verify_limit:
                        mode_name, trigger = "FINALIZE", "verification_stagnation"
                        forced_stall = True
                        remaining_tools = state["remaining_tool_calls"] = feats["remaining_tools"] = 0
                feats["verification_stagnant"] = verification_stagnant
            trace["state_policy_history"].append({"step": step, "mode": mode_name, "trigger": trigger, **feats})
            trace["mode_counts"][mode_name] += 1
            state["state_policy"] = {"mode": mode_name, "trigger": trigger}
            focus_ids = policy_rules.allowed_focus_ids(mode_name, state)
            allowed_here = policy_rules.allowed_actions(mode_name, available)
            finish_only = finish_only or allowed_here == ["finish"] or focus_ids == []
            if finish_only:
                allowed_here = ["finish"]
            round_instructions += policy_rules.guidance(mode_name)
            round_instructions += "\nAvailable actions this round: " + ", ".join(allowed_here) + "."
        action_schema = json.loads(json.dumps(schema))
        if compact and monitor is not None:
            if delta_wire and monitor.plan is not None:
                from eviground.grounding.dag_monitor import compact_delta_instructions

                action_schema["properties"]["monitor"] = monitor.delta_schema(
                    evidence_ids=monitor.evidence_ids(observations))
                round_instructions = round_instructions.replace(
                    COMPACT_INSTRUCTIONS, compact_delta_instructions(), 1)
            else:
                action_schema["properties"]["monitor"] = monitor.schema(
                    compact=True, evidence_ids=monitor.evidence_ids(observations))
                if monitor.plan is None:
                    (action_schema["properties"]["monitor"], action_schema["$defs"]) = (
                        constrained_initial_monitor_schema(action_schema["properties"]["monitor"]))
        if plain_conditions is not None:
            action_schema["properties"]["condition_checks"] = condition_check_schema(plain_conditions, allowed, evidence_objects)
        if finish_only:
            action_schema["properties"]["action"] = enum("finish")
            if paper and not annealing:
                round_instructions += "\nVerify using existing evidence and return finish. Return null if any essential condition remains unverified."
        if compact or state_policy:
            action_schema = constrained_action_schema(
                action_schema, allowed_here if state_policy else ["finish"] if finish_only else available,
                pending_node_ids=[n["id"] for n in monitor.plan["nodes"] if n["status"] == "pending"]
                if delta_wire and monitor is not None and monitor.plan is not None else (),
                allowed_focus_ids=focus_ids if state_policy else None,
            )
        if no_repeat:
            action_schema = exclude_acquired_actions(
                action_schema, state["unavailable_evidence_actions"], known, allowed_here if state_policy else available,
                invalid_focus_groups=[list(ids) for ids in sorted(invalid_focus_groups)])
        call = {
            "stage": "react_decision",
            "role": "multimodal_evidence_planner",
            "step": step,
            "images": [v["image"] for v in views],
        }
        if monitor is not None:
            call["role"] = "multimodal_dag_monitor_and_executor"
        calls.append(call)
        trace["react_decision_calls"] = step + 1
        from eviground.api.usage_log import save_progress
        from eviground.grounding.recovery import sample_recovery

        if sample_recovery.get() is not None:
            sample_recovery.get()['call_stage'] = 'react_decision'
        save_progress()
        model_state = compact_state(state, monitor) if compact else state
        feedback = None
        if compact:
            feedback = {key: model_state.pop(key) for key in (
                "observations", "unavailable_evidence_actions", "task_dag", "ready_node_ids", "active_target_ids",
                "supporting_evidence_objects", "supporting_evidence_ids",
                "discarded_exclusions", "required_inspection_ids", "remaining_tool_calls",
                "remaining_plan_repairs", "policy_annealing") if key in model_state}
            if state_policy:
                feedback["state_policy"] = model_state.pop("state_policy")
            if (any(isinstance(value, dict) and set(value) == {"same_as"}
                    for observation in feedback["observations"] for value in observation.values()) or
                    any(isinstance(value, dict) and set(value) == {"same_as_view"}
                        for observation in feedback["observations"]
                        for view in observation.get("views", []) for value in view.values())):
                round_instructions += OBSERVATION_REFERENCE_INSTRUCTIONS
            if not dialogue_history and any(isinstance(value, dict) and set(value) in (
                    {"same_as_action"}, {"same_as_task_dag"})
                   for action in model_state.get("previous_actions", [])
                   for value in action.get("monitor", {}).values()):
                round_instructions += HISTORY_REFERENCE_INSTRUCTIONS
        request_views = views
        if dialogue_history:
            # Earlier assistant actions and raw observations remain in the conversation.
            model_state.pop("previous_actions")
            if dialogue:
                model_state = {"views": model_state["views"][sent_views:]}
            request_views = views[sent_views:]
            feedback["observations"] = feedback["observations"][sent_observations:]
        if compact:
            # Serialize only after controller bookkeeping has used the lists.
            model_state = compact_prompt_tables(model_state)
            feedback = compact_prompt_tables(feedback)
            round_instructions += TABLE_INSTRUCTIONS
        if compact:
            image_parts, image_indices = evidence_image_parts(request_views)
            if len(image_parts) != len(request_views):
                model_state["view_image_indices"] = image_indices
            call["sent_image_count"] = len(image_parts)
            call["view_image_indices"] = image_indices
        else:
            image_parts = [image_part(v["image"]) for v in request_views]
        user_content = [{"type": "text", "text": json.dumps(
            model_state, ensure_ascii=False, **({"separators": (",", ":")} if compact else {}))},
            *image_parts]
        if feedback is not None:
            user_content.append({"type": "text", "text": json.dumps(
                feedback, ensure_ascii=False, separators=(",", ":"))})
        request_started = perf_counter()
        try:
            response = chat(
            [
                {"role": "system", "content": round_instructions},
                *dialogue,
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            max_tokens=decision_max_tokens(),
            json_mode=True,
            **schema_kwargs("react_action", action_schema),
            )
        except APIError as exc:
            diagnostic = exc.diagnostic
            if (diagnostic.get("failure_kind") != "response_schema"
                    and diagnostic.get("stage") != "response_json_parse"):
                raise
            if state_policy and diagnostic.get("stage") == "response_schema_validate":
                blocked = state_policy_rejection(getattr(exc.__cause__, "instance", None),
                                                 step, mode_name, allowed_here, focus_ids)
                if blocked is not None:
                    trace["blocked_requests"].append(blocked)
            if paper:
                trace["paper_finish_checks_assessable"] = False
            call.update(error=str(exc), api_diagnostic=diagnostic, usage=diagnostic.get("usage"))
            repair_failures += 1
            error = diagnostic.get("validation_error", str(exc))
            observation = {"tool": "response_check", "error": error, "no_evidence_acquired": True}
            observations.append(observation)
            trace["steps"].append({"action": {"action": "response_check"}, "observation": observation})
            save_progress()
            if finish_only or not paper:
                decision = {"predicted_id": None, "reason": str(exc), "evidence": [], "unresolved": [error]}
                trace["terminal_response_failure"] = diagnostic["failure_kind"]
                termination_reason = ("stagnation" if forced_stall else "budget_exhausted" if finish_only
                                      else "invalid_model_response")
                break
            continue
        finally:
            timings["model_requests"] = timings.get("model_requests", 0) + perf_counter() - request_started
        call.update(
            response=response["_content"],
            usage=response.get("usage"),
            **response.get("_request", {}),
        )
        save_progress()
        if dialogue_history:
            dialogue.extend([{"role": "user", "content": user_content},
                             {"role": "assistant", "content": response["_content"]}])
            sent_views, sent_observations = len(views), len(observations)
        if response.get("_finish_reason") != "stop":
            raise ValueError("ReAct action response is incomplete")
        action = parse_json_object(response["_content"])
        actions.append(action)
        if state_policy:
            blocked = state_policy_rejection(action, step, mode_name, allowed_here, focus_ids)
            if blocked is not None:
                trace["blocked_requests"].append(blocked)
                error = f"State policy {mode_name} rejected {action['action']}: {blocked['reason']}"
                observation = {"tool": "state_policy_check", "error": error, "no_evidence_acquired": True}
                observations.append(observation)
                trace["steps"].append({"action": action, "observation": observation})
                repair_failures += 1
                if finish_only or (not paper and successful_budget and repair_failures > repair_limit):
                    decision = {"predicted_id": None, "reason": error, "evidence": [], "unresolved": [error]}
                    termination_reason = ("stagnation" if forced_stall else
                                          "budget_exhausted" if remaining_tools == 0 or last_decision
                                          else "repair_exhausted")
                    break
                continue
        if action.get("action") not in available:
            raise ValueError("ReAct returned an unavailable action")
        finish_check = None
        if paper and action["action"] == "finish":
            finish_check = {"step": step, "predicted_id": action.get("predicted_id"),
                            "before_final_verification": not finish_only, "rejected_unverified_condition": False}
            trace["paper_finish_checks"].append(finish_check)
        if monitor is not None or successful_budget or paper:
            try:
                if action["action"] == "finish":
                    validate_decision(action, query, allowed, known)
                if plain_conditions is not None:
                    update_condition_checks(condition_checks, action["condition_checks"], plain_conditions,
                                            allowed, evidence_objects)
                    if action["action"] == "finish":
                        if action.get("predicted_id") is not None:
                            if action.get("unresolved"):
                                raise FinishNeedsEvidence("Finish cannot select a target while conditions remain unresolved")
                            verify_remaining_candidate(action, condition_checks, plain_conditions, allowed)
                        elif not any(text.strip() for text in action.get("unresolved", [])):
                            raise ValueError("Abstention must state missing evidence in unresolved")
                if monitor is not None:
                    action["monitor"] = monitor.decode(action.get("monitor"))
                    event = monitor.update(action.get("monitor"), action, observations)
                    trace["dag_monitor_current_node_id"] = event["current_node_id"]
            except ValueError as exc:
                repair_failures += 1
                if finish_check is not None:
                    finish_check["rejected_unverified_condition"] = isinstance(exc, FinishNeedsEvidence)
                if monitor is not None and monitor.plan is not None:
                    trace["dag_monitor_current_node_id"] = monitor.plan["current_node_id"]
                observation = {"tool": "monitor_check" if monitor is not None else "finish_check", "error": str(exc),
                               "no_evidence_acquired": True}
                observations.append(observation)
                trace["steps"].append({"action": action, "observation": observation})
                if (finish_only if paper else last_decision or repair_failures > repair_limit):
                    decision = {"predicted_id": None, "reason": str(exc) if paper else repair_reason,
                                "evidence": [], "unresolved": [str(exc)]}
                    termination_reason = ("stagnation" if forced_stall else
                                          "budget_exhausted" if paper and last_decision else "repair_exhausted")
                    break
                continue
        if action.get("action") == "finish":
            decision = validate_decision(action, query, allowed, known)
            oid = decision["predicted_id"]
            if (policy["category_inspection_required"]
                    and best_ranks.get(oid) in (2, 3, 4, 5) and oid not in inspected):
                gap = "The selected target is an alternative-only category match and has not been visibly inspected. Inspect it with plausible primary matches; distance alone is not category evidence."
                if finish_check is not None:
                    finish_check["rejected_unverified_condition"] = True
                if not finish_only:
                    if monitor is not None and (paper or repair_failures < repair_limit) and "inspect" in available:
                        required_inspections.add(oid)
                        event = monitor.require_inspection(oid, observations)
                        trace["dag_monitor_current_node_id"] = event["current_node_id"]
                        gap += (f" The DAG has reopened stage {event['current_node_id']} for inspection; "
                                "use that nonterminal stage and keep final verification finish-only.")
                    observation = {"tool": "finish_check", "missing": gap}
                    observations.append(observation)
                    trace["steps"].append(
                        {"action": action, "observation": observation}
                    )
                    if successful_budget:
                        repair_failures += 1
                        if not paper and repair_failures > repair_limit:
                            decision = {"predicted_id": None, "reason": repair_reason,
                                        "evidence": [], "unresolved": [gap]}
                            termination_reason = "repair_exhausted"
                            break
                    continue
                decision.setdefault("unresolved", []).append(gap)
                if monitor is not None or successful_budget or paper:
                    decision["predicted_id"] = None
            if forced_stall:
                termination_reason = "stagnation"
            elif last_decision or (remaining_tools == 0 and len(available) > 1):
                termination_reason = "budget_exhausted"
            break
        if remaining_tools == 0 or last_decision:
            raise ValueError("ReAct must finish when the evidence budget is exhausted")
        focus = action.get("focus_ids")
        try:
            if (
                not isinstance(focus, list)
                or not focus
                or len(set(focus)) != len(focus)
                or any((type(i) is not int or i not in known for i in focus))
            ):
                if (no_repeat and isinstance(focus, list) and focus
                        and all(type(i) is int and i in known for i in focus)
                        and len(set(focus)) != len(focus)):
                    invalid_focus_groups.add(tuple(sorted(focus)))
                raise ValueError(
                    "Supply distinct known focus_ids for evidence acquisition"
                )
            camera = {
                key: action.get(key) if action.get(key) is not None else default
                for key, default in (("azimuth_deg", 315), ("elevation_deg", 30))
            } if action["action"] == "inspect" else {}
            signature = json.dumps(
                evidence_action_key(action),
                sort_keys=True,
            )
            if signature in signatures:
                raise ValueError(
                    "This observation was already acquired; select different evidence or finish"
                )
            if action["action"] == "inspect":
                if len(focus) > 12:
                    raise ValueError(
                        "Inspect at most 12 objects; select the relevant comparison group"
                    )
                render_started = perf_counter()
                try:
                    rendered = [
                    render_action(
                        {**action, **camera, "focus_ids": focus[offset : offset + 6]},
                        objects,
                        xyz,
                        rgb,
                        ids,
                        Path(out),
                        2000 + 2 * step + offset // 6,
                    )
                    for offset in range(0, len(focus), 6)
                    ]
                finally:
                    timings["supplemental_render"] = timings.get("supplemental_render", 0) + perf_counter() - render_started
                trace["rendered_panel_count"] += sum(v.get("views_rendered", 1) for v in rendered)
                trace["rendered_image_count"] += len(rendered)
                trace["rendered_file_count"] += sum(1 + len(v.get("panels", [])) for v in rendered)
                views.extend(rendered)
                inspected.update(
                    (i for view in rendered for i in view.get("marked_ids", []))
                )
                observation = {
                    "tool": "render",
                    "focus_ids": focus,
                    "camera_defaults_used": [
                        key for key in camera if action.get(key) is None
                    ],
                    "views": [
                        {k: v for k, v in view.items() if k not in ("image", "panels")}
                        for view in rendered
                    ],
                }
                trace["internal_usage"]["render"] += sum(
                    (v.get("views_rendered", 1) for v in rendered)
                )
            elif action["action"] == "measure":
                measurement_started = perf_counter()
                try:
                    observation = measure(
                        focus, objects, parsed, candidates, query, action.get("frame")
                    )
                finally:
                    timings["geometry_measure"] = timings.get("geometry_measure", 0) + perf_counter() - measurement_started
                trace["internal_usage"]["compute"] += 1
            else:
                raise ValueError("Unknown evidence action")
            signatures.add(signature)
        except ValueError as exc:
            observation = {
                "tool": action.get("action"),
                "error": str(exc),
                "no_evidence_acquired": True,
            }
        if monitor is not None:
            observation["evidence_id"] = f"observation_{step + 1}"
            observation["monitor_node_id"] = monitor.plan["current_node_id"]
        elif plain_conditions is not None and not observation.get("no_evidence_acquired"):
            evidence_id = f"observation_{step + 1}"
            observation["evidence_id"] = evidence_id
            evidence_objects[evidence_id] = set(observation.get("focus_ids", [])) | {
                row["id"] for row in observation.get("objects", [])
            }
        if not observation.get("no_evidence_acquired"):
            tool_calls_used += 1
        elif successful_budget or paper:
            repair_failures += 1
        observations.append(observation)
        trace["steps"].append({"action": action, "observation": observation})
        if not paper and successful_budget and repair_failures > repair_limit:
            decision = {"predicted_id": None, "reason": repair_reason,
                        "evidence": [], "unresolved": [observation["error"]]}
            termination_reason = "repair_exhausted"
            break
    oid = decision["predicted_id"]
    selected = next((o for o in candidates if o["bbox_id"] == oid), None)
    trace.update(
        stop_reason="react_finish",
        final_candidate_ids=allowed,
        react_final_decision=decision,
        final_evidence_state={
            "status": "tentative" if oid is not None else "missing",
            "missing": decision.get("unresolved", []),
        },
    )
    if monitor is not None:
        trace.update(stop_reason="dag_monitor_finish" if oid is not None else "dag_monitor_abstained",
                     dag_monitor_final_plan=monitor.plan,
                     dag_monitor_active_target_ids=monitor.active_ids(),
                     final_candidate_ids=monitor.active_ids())
    trace["react_budget"] = {
        "accounting": "successful_tools" if successful_budget else "nonterminal_decisions",
        "evidence_limit": limit, "available_tool_limit": tool_limit, "repair_limit": repair_limit,
        "max_decision_calls": decision_limit, "successful_tool_calls": tool_calls_used,
        "failed_checks": repair_failures, "decision_calls": trace.get("react_decision_calls", len(actions)),
        "repair_calls": repair_calls_used,
    }
    if paper:
        trace["react_budget"].update(accounting="decision_rounds", evidence_limit=None,
                                     available_tool_limit=None, repair_limit=None)
    if monitor is not None:
        trace["dag_monitor_budget"] = trace["react_budget"]
    trace["termination_cause"] = termination_reason or ("supported_finish" if oid is not None else "abstained")
    trace["steps"].append({"action": "finish", "decision": decision})
    trace["internal_usage"]["render"] += len(overview)
    trace["internal_usage"]["visual_check"] += len(actions)
    return {
        "query": query,
        "predicted_id": oid,
        "bbox_3d": selected["bbox_3d"] if selected else None,
        "implementation_version": settings()["version"],
        "prediction_source": (("dag_monitor_tentative" if monitor is not None else "react_tentative")
                              if oid is not None else "abstained"),
        "decision_status": "tentative" if oid is not None else "missing",
        "images": [v["image"] for v in views],
        "response": call.get("response", ""),
        "decision_reasons": [decision["reason"]],
        "scene_evidence": decision,
        "active_trace": trace,
    }
