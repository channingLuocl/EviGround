"""Recover target candidates from predicted instances and the scene overview."""

import json

from eviground.api.client import chat, image_part, parse_json_object, APIError
from eviground.api.response_schemas import array, obj, schema_kwargs
from eviground.categories.hypotheses import category_names


MAX_ADDITIONS = 6
MIN_CATEGORY_POOL = 4


def visual_candidate_additions(query, target_names, objects, candidates, overview, calls):
    """Return a small visual shortlist without modifying classifier labels."""
    existing = [item["bbox_id"] for item in candidates]
    remaining = {item["bbox_id"]: item for item in objects if item["bbox_id"] not in existing}
    limit = min(MAX_ADDITIONS, len(remaining))
    payload = {
        "description": query,
        "parsed_target": target_names,
        "already_retained_ids": existing,
        "scene_instances": [
            {"id": item["bbox_id"], "labels": category_names(item)[:3],
             "box": [round(value, 2) for value in item["bbox_3d"]]}
            for item in objects
        ],
        "max_additional_ids": limit,
    }
    views = [overview[0]["image"], overview[-1]["image"]]
    messages = [
        {"role": "system", "content":
         "Shortlist additional possible targets for the original description. Use the numbered "
         "scene views, spatial context and instance boxes [cx, cy, cz, sx, sy, sz] in meters. "
         "The predicted labels can be wrong. Use visible shape, color, size and landmarks even "
         "if all labels differ from the target wording. Select the described target, not its "
         "landmarks. List only plausible additional IDs, best first, without duplicates. "
         "Use an empty list if none is plausible."},
        {"role": "user", "content": [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
            *(image_part(view) for view in views),
        ]},
    ]
    schema = obj({"ids": {**array({"type": "integer", "enum": sorted(remaining)}),
                           "maxItems": limit}})
    call = {"stage": "candidate_retrieval", "images": views}
    calls.append(call)
    try:
        result = chat(messages, max_tokens=160, temperature=0, json_mode=True,
                      **schema_kwargs("visual_candidates", schema))
        call.update(response=result["_content"], usage=result.get("usage"),
                    **result.get("_request", {}))
        selected = parse_json_object(result["_content"]).get("ids")
        if (result.get("_finish_reason") != "stop" or not isinstance(selected, list)
                or len(selected) > limit
                or any(type(i) is not int or i not in remaining for i in selected)
                or len(selected) != len(set(selected))):
            raise ValueError("Visual candidate retrieval returned an invalid shortlist")
    except APIError as exc:
        call.update(error=str(exc), api_diagnostic=exc.diagnostic)
        raise
    except ValueError as exc:
        call["error"] = str(exc)
        raise
    return [remaining[i] for i in selected]
