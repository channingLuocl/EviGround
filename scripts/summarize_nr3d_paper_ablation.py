"""Audit a completed E0 full run and E1–E5 subset runs for the Nr3D paper."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from eviground.categories.hypotheses import sha256
from eviground.evaluation.costs import revision_metrics, summarize_revisions
from eviground.evaluation.run_storage import write_json
from eviground.evaluation.selective import correct as selective_correct
from summarize_nr3d_ablation import paired, read, require


SUBSET_SIZE = 1500
FULL_SIZE = 7805
GROUPS = {"overall": (None, None), "easy": ("easy", True), "hard": ("easy", False),
          "dep": ("view_dep", True), "indep": ("view_dep", False)}


def indexed(rows, count, context):
    index = {row["csv_row"]: row for row in rows}
    require(len(rows) == len(index) == count, f"{context}: missing or duplicate rows")
    return index


def percentage(count, total):
    return 100 * count / total if total else None


def observed(values, total):
    return dict(observed=len(values), missing=total - len(values),
                mean=mean(values) if values else None)


def same_settings(manifest):
    policy = {k: v for k, v in manifest["policy"].items()
              if k not in {"evidence_tools", "dag_monitor_enabled",
                           "policy_annealing_enabled", "policy_annealing_schedule",
                           "policy_mode", "state_coverage"}}
    api = {k: v for k, v in manifest["api"].items() if k != "api_slot_dir"}
    categories = manifest["categories"]
    return (manifest["models"], manifest["scene_root"], manifest["query_syntax"],
            manifest["review_limit"], policy, api,
            categories["source_predictions_sha256"], categories["source_config_sha256"])


def audit_manifest(manifest, name, protocol, selection, selection_hash, reference):
    variant = protocol["conditions"][name]
    policy = manifest["policy"]
    evidence_tools = {"inspect": bool(variant["inspect"]), "measure": bool(variant["measure"]),
                      "category_inspection_required": bool(variant["guard"])}
    require(manifest["selection_sha256"] == selection_hash
            and manifest["rows"] == list(selection.values()),
            f"{name}: wrong frozen selection")
    scenes = {row["scene"] for row in selection.values()}
    require(manifest["scene_sha256"].keys() == manifest["categories"]["files"].keys() == scenes,
            f"{name}: wrong scene inputs")
    require(manifest["evaluation_policy"] == "single_pass"
            and manifest["code_sha256"] == protocol["source_sha256"]
            and manifest["models"] == {"EVIGROUND_MODEL": protocol["model"],
                                       "EVIGROUND_BASE_URL": protocol["base_url"]},
            f"{name}: inference protocol mismatch")
    require(manifest["review_limit"] == protocol["review_limit"]
            and policy["successful_tool_budget"] is True
            and policy["dag_monitor_repair_limit"] == protocol["repair_limit"]
            and policy["max_decision_rounds"] == protocol["max_decision_calls"]
            and policy["paper_ablation"] is True
            and policy["stagnation_rounds"] == protocol["stagnation_rounds"]
            and policy["evidence_tools"] == evidence_tools
            and policy["dag_monitor_enabled"] == bool(variant["monitor"])
            and policy["policy_annealing_enabled"] == bool(variant["annealing"])
            and policy.get("policy_mode") == variant.get("policy_mode")
            and manifest["categories"]["gate"]["top_k"] == variant["top_k"],
            f"{name}: variant switches or shared budget mismatch")
    if reference is not None:
        require(same_settings(manifest) == same_settings(reference)
                and all(manifest["scene_sha256"][scene] == reference["scene_sha256"].get(scene) for scene in scenes),
                f"{name}: controls differ from E0")
        if variant["annealing"]:
            require(policy["policy_annealing_schedule"] == reference["policy"]["policy_annealing_schedule"],
                    f"{name}: annealing schedule differs from E0")
        if variant["top_k"] == 5:
            require(all(manifest["categories"]["files"][scene] == reference["categories"]["files"].get(scene)
                        for scene in scenes),
                    f"{name}: Top-5 scene category inputs differ from E0")


def audit_run(directory, name, protocol, selection, selection_hash, reference):
    manifest = read(directory / "manifest.json")
    audit_manifest(manifest, name, protocol, selection, selection_hash, reference)
    top_k = manifest["categories"]["gate"]["top_k"]

    document = read(directory / "results.json")
    summary = document["summary"]
    require(summary["complete"] is True and summary["processed"] == summary["selected_total"] == len(selection)
            and summary["pending"] == 0, f"{name}: incomplete run")
    results = indexed(document["results"], len(selection), name)
    require(results.keys() == selection.keys(), f"{name}: result selection mismatch")
    for key, row in results.items():
        require(all(row.get(k) == v for k, v in selection[key].items())
                and row["category_top_k"] == top_k
                and type(row.get("correct")) is bool, f"{name}/q{key:05d}: invalid evaluation row")
        expected = not row.get("error") and row["predicted_id"] is not None and row["predicted_id"] == row["target_id"]
        require(row["correct"] == expected, f"{name}/q{key:05d}: invalid score")
        if "correct_with_fallback" in row:
            used = not row.get("error") and row["predicted_id"] is None and row.get("fallback_id") is not None
            final = row["fallback_id"] if used else row["predicted_id"]
            require(row.get("fallback_used") is used and row.get("final_predicted_id") == final
                    and row["correct_with_fallback"] is (expected or (used and final == row["target_id"]))
                    and row.get("fallback_correct") is ((final == row["target_id"]) if used else None),
                    f"{name}/q{key:05d}: invalid fallback score")
    require(sum(row["correct"] for row in results.values()) == summary["correct"],
            f"{name}: inconsistent correct count")
    return manifest, results


def audit_trace(case, row, manifest, limit):
    ident = f"{case.parent.name}/{case.name}"
    require(read(case / "evaluation.json") == row, f"{ident}: inconsistent saved evaluation")
    prediction_file = case / "prediction.json"
    prediction = None if row.get("error") else read(prediction_file)
    if prediction is not None:
        require(prediction["query"] == row["query"] and prediction["predicted_id"] == row["predicted_id"]
                and prediction["category_top_k"] == row["category_top_k"]
                and prediction["category_input"]["table_sha256"] == manifest["categories"]["files"][row["scene"]]
                and prediction["gt_categories_supplied_to_model"] is False
                and prediction["query_target_id_supplied_to_model"] is False,
                f"{ident}: invalid prediction provenance")
        require(row.get("category_candidate_recall") is (row["target_id"] in prediction["category_target_ids"]),
                f"{ident}: inconsistent candidate coverage")
        if "correct_with_fallback" in row:
            fallback_id = prediction.get("fallback_id")
            require(fallback_id == row.get("fallback_id")
                    and prediction.get("final_predicted_id") == row.get("final_predicted_id")
                    and (fallback_id is None or fallback_id in prediction["category_target_ids"]),
                    f"{ident}: inconsistent fallback prediction")

    run_file = case / "run.json"
    if not run_file.is_file():
        require(row.get("error"), f"{ident}: missing inference trace")
        return {}, {}, None
    run = read(run_file)
    require(run["query"] == row["query"] and run["model"] == manifest["models"]["EVIGROUND_MODEL"]
            and run["gt_categories_supplied_to_model"] is False
            and run["query_target_id_supplied_to_model"] is False, f"{ident}: invalid run provenance")
    for call in run.get("calls", []):
        model = call.get("response_model")
        require(model is None or model.casefold() == run["model"].casefold(), f"{ident}: response model mismatch")

    trace = run.get("active_trace", {})
    if "react_evidence_policy" in trace:
        policy = manifest["policy"]
        tools = policy["evidence_tools"]
        available = [name for name in ("inspect", "measure") if tools[name]] + ["finish"]
        require(trace["react_evidence_policy"] == tools and trace["react_available_actions"] == available
                and trace["policy_annealing_enabled"] is policy["policy_annealing_enabled"]
                and trace["max_decision_rounds"] == limit
                and (trace["interface"] == "multimodal_react_dag_monitor") == policy["dag_monitor_enabled"],
                f"{ident}: trace violates group controls")
        if prediction is not None:
            require(all(action["action"] in available for action in trace["react_actions"])
                    and trace["react_budget"]["accounting"] == "decision_rounds"
                    and isinstance(trace.get("paper_finish_checks"), list),
                    f"{ident}: completed trace lacks the paper budget or permits a disabled action")
        require("react_budget" not in trace or trace["react_budget"]["max_decision_calls"] == limit,
                f"{ident}: trace has wrong decision limit")
    decision_rounds = trace.get("react_decision_calls")
    if decision_rounds is None and "parse_query" in run.get("stage_timings_s", {}):
        decision_rounds = 0
    require(decision_rounds is None or type(decision_rounds) is int and 0 <= decision_rounds <= limit,
            f"{ident}: decision limit violated")
    return trace, run, decision_rounds


def online_latency(run):
    timings = run.get("cost", {}).get("cumulative_stage_timings_s", {})
    current = run.get("stage_timings_s", {})
    if "parse_query" not in current or run.get("cost", {}).get("online_latency_complete") is not True:
        return None
    return sum(seconds for stage, seconds in (timings or current).items()
               if stage not in {"load_categories", "load_scene"})


def diagnose(records, runs, limit):
    metrics = {name: [] for name in ("decision_rounds", "inspect_attempts", "measure_attempts",
                                     "inspect_successes", "measure_successes", "prompt_tokens",
                                     "completion_tokens", "online_latency_s")}
    premature, budget_count, revisions = [], 0, []
    for row, (trace, run, decisions) in zip(records.values(), runs, strict=True):
        cost = run.get("cost", {})
        if decisions is not None:
            metrics["decision_rounds"].append(decisions)
            budget_count += decisions == limit
        latency = online_latency(run)
        if latency is not None:
            metrics["online_latency_s"].append(latency)
        for name in metrics.keys() - {"decision_rounds", "online_latency_s"}:
            if cost.get(name) is not None:
                metrics[name].append(cost[name])
        if trace.get("paper_finish_checks_assessable") is not False and isinstance(trace.get("paper_finish_checks"), list):
            events = trace["paper_finish_checks"]
            premature.append(any(event["predicted_id"] is not None and event["before_final_verification"]
                                 and event["rejected_unverified_condition"] for event in events))
        if history := trace.get("dag_monitor_history"):
            revision = revision_metrics(trace)
            if all("reopened_completed_node_ids" in event for event in history):
                revision["dag_reopened"] = any(event["reopened_completed_node_ids"] for event in history)
            revisions.append({**row, "cost": revision})

    total = len(records)
    results = {name: observed(values, total) for name, values in metrics.items()}
    values = sorted(metrics["online_latency_s"])
    if values:
        index = (len(values) - 1) * 0.95
        lower, upper = math.floor(index), math.ceil(index)
        p95 = values[lower] + (values[upper] - values[lower]) * (index - lower)
    else:
        p95 = None
    results["online_latency_s"]["p95"] = p95
    results["premature_submission"] = dict(cases=sum(premature), assessable=len(premature),
                                           unassessable=total - len(premature),
                                           pct=percentage(sum(premature), len(premature)))
    decisions = len(metrics["decision_rounds"])
    results["decision_limit"] = dict(cases=budget_count, observed=decisions, missing=total - decisions,
                                     pct=percentage(budget_count, decisions))
    revision_stats = summarize_revisions(revisions)
    for revision in ("dag_reopened", "candidates_restored"):
        result = revision_stats[revision]
        result["missing_history_samples"] = total - result["observed_samples"]
        results[revision] = result
    return results


def error_breakdown(rows):
    return dict(
        technical_error=sum(bool(row.get("error")) for row in rows),
        target_outside_pool=sum(row.get("category_candidate_recall") is False and not row.get("error")
                                for row in rows),
        null_with_target_in_pool=sum(row.get("category_candidate_recall") is True
                                     and row["predicted_id"] is None and not row.get("error") for row in rows),
        wrong_id_with_target_in_pool=sum(row.get("category_candidate_recall") is True
                                         and row["predicted_id"] is not None and not row["correct"]
                                         and not row.get("error") for row in rows),
        unknown_candidate_coverage=sum(row.get("category_candidate_recall") is None and not row.get("error")
                                       for row in rows),
    )


def inputs(study):
    protocol = read(study / "protocol.json")
    require(set(protocol["conditions"]) - {"ST"} == {f"E{i}" for i in range(6)}, "Expected E0–E5 with optional ST")
    full, subset = study / "nr3d_val.json", study / "nr3d_subset_1500.json"
    full_hash, subset_hash = sha256(full), sha256(subset)
    require(full_hash == protocol["full_manifest_sha256"] and subset_hash == protocol["subset_sha256"],
            "Frozen selections changed")
    package = study / "source" / "eviground"
    source_hashes = {path.relative_to(package).as_posix(): sha256(path)
                     for path in package.rglob("*.py") if not path.name.startswith("._")}
    require(source_hashes and source_hashes == protocol["source_sha256"], "Frozen inference source changed")
    full_rows = indexed(read(full)["rows"], FULL_SIZE, "Full selection")
    subset_rows = indexed(read(subset)["rows"], SUBSET_SIZE, "Subset")
    require(all(row == full_rows.get(key) for key, row in subset_rows.items()), "Invalid subset identity")
    return protocol, full_rows, subset_rows


def main_run_inputs(directory):
    return dict(directory=str(directory.resolve()), manifest_sha256=sha256(directory / "manifest.json"),
                results_sha256=sha256(directory / "results.json"))


def summarize(study):
    protocol, full_rows, subset_rows = inputs(study)
    receipt = study / "e0_source.json"
    source = read(receipt) if receipt.is_file() else None
    main_run = Path(source["directory"]) if source else study / "runs/E0"
    require(source is None or main_run_inputs(main_run) == source, "Frozen E0 results changed")
    limit = protocol["max_decision_calls"]
    grouped = {name: {key for key, row in subset_rows.items() if field is None or row[field] is value}
               for name, (field, value) in GROUPS.items()}
    require(all(grouped.values()), "Missing comparison subgroup")
    cases, final_cases, diagnostics, comparisons, final_comparisons, metrics = {}, {}, {}, {}, {}, []
    cohorts = {"E1": set(), "E2": set()}
    parsed_e0 = set()
    reference = None
    conditions = [f"E{i}" for i in range(6)]
    state_results = study / "runs/ST/results.json"
    if ("ST" in protocol["conditions"] and state_results.is_file()
            and read(state_results)["summary"]["complete"]):
        conditions.append("ST")
    for name in conditions:
        folder = main_run if name == "E0" else study / "runs" / name
        manifest, all_records = audit_run(folder, name, protocol, full_rows if name == "E0" else subset_rows,
                                          protocol["full_manifest_sha256" if name == "E0" else "subset_sha256"],
                                          reference)
        if name == "E0":
            reference = manifest
        records = cases[name] = {key: all_records[key] for key in subset_rows}
        final = final_cases[name] = {key: {"correct": selective_correct(record, True)}
                                   for key, record in records.items()}
        def audit_cases():
            for key, row in records.items():
                trace, run, decisions = audit_trace(folder / f"q{key:05d}", row, manifest, limit)
                parsed = run.get("parsed_query")
                if name == "E0" and isinstance(parsed, dict):
                    parsed_e0.add(key)
                    for group, field in (("E1", "Attributes"), ("E2", "Relations")):
                        if parsed.get(field):
                            cohorts[group].add(key)
                yield trace, run, decisions

        if name in ("E0", "E4"):
            diagnostics[name] = diagnose(records, audit_cases(), limit)
        else:
            for _ in audit_cases():
                pass
        row = dict(condition=name, correct=sum(r["correct"] for r in records.values()))
        row["correct_with_fallback"] = sum(r["correct"] for r in final.values())
        for group, keys in grouped.items():
            row[group + "_accuracy_pct"] = percentage(sum(records[key]["correct"] for key in keys), len(keys))
            row[group + "_accuracy_with_fallback_pct"] = percentage(sum(final[key]["correct"] for key in keys),
                                                                     len(keys))
        row["errors"] = sum(bool(r.get("error")) for r in records.values())
        row["nulls"] = sum(r["predicted_id"] is None for r in records.values())
        row["abstentions"] = sum(r["predicted_id"] is None and not r.get("error") for r in records.values())
        row["abstention_pct"] = percentage(row["abstentions"], len(records))
        eligible = [r for r in records.values() if type(r.get("category_candidate_recall")) is bool]
        covered = [r for r in eligible if r["category_candidate_recall"]]
        row.update(candidate_coverage_known=len(eligible), candidate_coverage_missing=len(records) - len(eligible),
                   candidate_coverage_pct=percentage(len(covered), len(eligible)),
                   covered_but_incorrect=sum(not r["correct"] for r in covered))
        if name != "E0":
            comparisons[name] = {group: paired({key: cases["E0"][key] for key in keys},
                                               {key: records[key] for key in keys})
                                 for group, keys in grouped.items()}
            final_comparisons[name] = {group: paired({key: final_cases["E0"][key] for key in keys},
                                                     {key: final[key] for key in keys})
                                       for group, keys in grouped.items()}
        row["e0_minus_condition_pp"] = comparisons[name]["overall"]["left_minus_right_pp"] if name != "E0" else None
        row["e0_minus_condition_with_fallback_pp"] = (final_comparisons[name]["overall"]["left_minus_right_pp"]
                                                      if name != "E0" else None)
        metrics.append(row)
        print(f"Audited {name}: {row['correct']}/{len(records)} on the frozen subset", flush=True)

    for name, keys in cohorts.items():
        base = {key: cases["E0"][key] for key in keys}
        variant = {key: cases[name][key] for key in keys}
        diagnostics[name] = dict(
            cohort="nonempty E0 parsed Attributes" if name == "E1" else "nonempty E0 parsed Relations",
            e0_missing_parse=len(subset_rows) - len(parsed_e0),
            paired=paired(base, variant) if keys else None,
            e0_error_breakdown=error_breakdown(base.values()),
            variant_error_breakdown=error_breakdown(variant.values()),
        )
    diagnostics["E5"] = {name: error_breakdown(cases[name].values()) for name in ("E0", "E5")}
    require(source is None or main_run_inputs(main_run) == source, "Frozen E0 results changed during audit")
    report = dict(model=protocol["model"], max_decision_calls=limit, e0_full_source_rows=FULL_SIZE,
                  e0_source=source,
                  queries_per_condition=len(subset_rows), subgroup_sizes={k: len(v) for k, v in grouped.items()},
                  metrics=metrics, paired_comparisons=comparisons,
                  paired_comparisons_with_fallback=final_comparisons, diagnostics=diagnostics)
    write_json(study / "verified_summary.json", report)
    with (study / "ablation_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    summarize(parser.parse_args().study)


if __name__ == "__main__":
    main()
