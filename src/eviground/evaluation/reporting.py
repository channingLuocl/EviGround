"""Single-pass evaluation. Answers and annotated boxes stay in the coordinator."""

import json
from eviground.evaluation.run_storage import ensure_run_writable, write_json
from eviground.evaluation.metrics import bbox_iou_3d
from eviground.evaluation.costs import summarize_revisions
from eviground.evaluation.selective import selective_summary


def trajectory_metrics(trace):
    observations = trace.get("react_observations", [])
    return {
        "successful_tool_calls": sum(o.get("tool") in ("render", "measure")
                                     and not o.get("no_evidence_acquired") and not o.get("error")
                                     for o in observations),
        "decision_calls": trace.get("react_decision_calls", len(trace.get("react_actions", []))),
        "repair_calls": trace.get('react_budget', {}).get('repair_calls', sum(
            (bool(o.get('no_evidence_acquired')) or bool(o.get('error')) or o.get('tool') == 'finish_check')
            and i + 1 < trace.get('react_decision_calls', len(trace.get('react_actions', [])))
            for i, o in enumerate(observations))),
        "budget_exhausted": trace.get("termination_cause") == "budget_exhausted",
        "repair_exhausted": trace.get("termination_cause") == "repair_exhausted",
    }


def score_prediction(row, data, gt_box):
    scanrefer = row.get("dataset") == "scanrefer"
    strict = data.get("predicted_id")
    fallback = data.get("fallback_id")
    fallback_used = strict is None and fallback is not None
    iou = bbox_iou_3d(data["bbox_3d"], gt_box) if data.get("bbox_3d") and gt_box is not None else 0.0
    fallback_iou = (bbox_iou_3d(data["fallback_bbox_3d"], gt_box)
                    if fallback_used and data.get("fallback_bbox_3d") and gt_box is not None else 0.0)
    correct = strict is not None and (iou >= .25 if scanrefer else strict == row["target_id"])
    fallback_correct = fallback_used and (fallback_iou >= .25 if scanrefer else fallback == row["target_id"])
    return {
        "predicted_id": strict,
        "final_predicted_id": fallback if fallback_used else strict,
        "correct": correct,
        **{key: data.get(key) for key in ("fallback_id", "fallback_bbox_3d", "fallback",
            "abstention_reason", "autonomous_closed_loop", "evidence_sufficiency")},
        "fallback_used": fallback_used,
        "fallback_iou_3d": fallback_iou if fallback_used else None,
        "fallback_correct": fallback_correct if fallback_used else None,
        "correct_with_fallback": correct or fallback_correct,
        "iou_3d_with_fallback": fallback_iou if fallback_used else iou,
        "evaluation_metric": "iou25" if scanrefer else "instance_id",
        "iou_3d": iou,
    }


def evaluate(row, prediction, log, top_k, gt_box=None):
    data = json.loads(prediction.read_text())
    run_path = prediction.parent / 'run.json'
    local_run = json.loads(run_path.read_text()) if run_path.exists() else {}
    if (
        data["query"] != row["query"]
        or data.get("category_top_k") != top_k
        or data.get("gt_categories_supplied_to_model") is not False
        or (data.get("query_target_id_supplied_to_model") is not False)
    ):
        raise ValueError(f"Prediction provenance mismatch: {prediction}")
    trace = data.get("active_trace", {})
    if row.get("dataset") == "scanrefer" and gt_box is None:
        raise ValueError("ScanRefer evaluation requires the independent target GT box")
    return {
        **row,
        "category_top_k": top_k,
        **score_prediction(row, data, gt_box),
        "decision_status": data.get("decision_status"),
        "api_calls": data.get("api_calls", 0),
        "api_attempts": data.get("api_attempts", 0),
        "call_usage": data.get("call_usage", []),
        "cost": local_run.get("cost", {}),
        "recovery_attempts": data.get("recovery_attempts", []),
        "pipeline_latency_s": data.get("pipeline_latency_s"),
        "implementation_version": data.get("implementation_version"),
        "prediction_source": data.get("prediction_source"),
        "stop_reason": trace.get("stop_reason"),
        **trajectory_metrics(trace),
        "prediction_path": str(prediction),
        "log": str(log),
    }


def summarize(results, total=None):
    total = len(results) if total is None else total
    correct = sum((r.get("correct") is True for r in results))
    answered = sum((r.get("predicted_id") is not None for r in results))
    return {
        "selected_total": total,
        "processed": len(results),
        "pending": total - len(results),
        "complete": len(results) == total,
        "completion_ratio": len(results) / total if total else None,
        "correct": correct,
        "accuracy": correct / total if total and results else None,
        "processed_accuracy": correct / len(results) if results else None,
        "answered": answered,
        "null_count": len(results) - answered,
        "errors": sum((bool(r.get("error")) for r in results)),
        "abstained": sum(
            (r.get("predicted_id") is None and (not r.get("error")) for r in results)
        ),
        "actual_api_attempts": sum((r.get("api_attempts", 0) for r in results)),
        "acc25": (
            sum((not r.get("error") and r.get("predicted_id") is not None
                 and r.get("iou_3d", 0) >= 0.25 for r in results)) / total
            if total and results
            else None
        ),
        "acc50": (
            sum((not r.get("error") and r.get("predicted_id") is not None
                 and r.get("iou_3d", 0) >= 0.5 for r in results)) / total if total and results else None
        ),
        "evaluation_policy": "single_pass",
        "judgment_revision": summarize_revisions(results),
        "selective": selective_summary(results, total),
    }


def report(output, results, total, *, selection=None):
    ensure_run_writable(output)
    if len({r["csv_row"] for r in results}) != len(results) or len(results) > total:
        raise ValueError("Results must be unique and fit the fixed query selection")
    selected = results if selection is None else selection
    if selection is not None:
        expected = {r["csv_row"]: r for r in selection}
        if len(selection) != total or len(expected) != total:
            raise ValueError("Frozen selection must be unique and match the total")
        for row in results:
            original = expected.get(row["csv_row"])
            if original is None or any(row.get(key) != original.get(key)
                                       for key in ("easy", "view_dep", "unique")):
                raise ValueError("Result groups disagree with the frozen selection")
    summary = summarize(results, total)
    groups = {
        key: {
            str(value): summarize([r for r in results if r.get(key) == value],
                                  sum(r.get(key) == value for r in selected))
            for value in sorted({r.get(key) for r in selected}, key=str)
        }
        for key in ("easy", "view_dep", "unique")
        if key != "unique" or any(key in row for row in selected)
    }
    write_json(
        output / "results.json",
        {
            "summary": summary,
            "groups": groups,
            "results": sorted(results, key=lambda r: r["csv_row"]),
        },
    )
    from eviground.evaluation.costs import summarize_costs
    write_json(output / 'cost_summary.json', summarize_costs(results, total))
    return summary
