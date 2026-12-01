import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import summarize_nr3d_paper_ablation as ablation
from run_nr3d_paper_ablation import reuse_main_run


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "SUBSET_SIZE", 4)
    monkeypatch.setattr(ablation, "FULL_SIZE", 5)
    rows = [dict(csv_row=i, query=f"Query {i}", scene=f"scene{i % 2}" if i < 5 else "excluded_scene",
                 target_id=i, easy=i in (1, 2), view_dep=i in (2, 3)) for i in range(1, 6)]
    selection_paths = [tmp_path / name for name in ("nr3d_val.json", "nr3d_subset_1500.json")]
    ablation.write_json(selection_paths[0], {"rows": rows})
    ablation.write_json(selection_paths[1], {"rows": rows[:4]})
    full_hash, subset_hash = map(ablation.sha256, selection_paths)
    base = dict(guard=1, monitor=1, annealing=1, inspect=1, measure=1, top_k=5)
    conditions = {f"E{i}": {**base, **changes} for i, changes in enumerate(
        ({}, {"inspect": 0, "guard": 0}, {"measure": 0}, {"monitor": 0}, {"annealing": 0},
         {"guard": 0, "top_k": 1}))}
    source = tmp_path / "source/eviground/core.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Frozen fixture\n")
    protocol = dict(conditions=conditions, max_decision_calls=3, review_limit=12, repair_limit=6, stagnation_rounds=3,
                    full_manifest_sha256=full_hash, subset_sha256=subset_hash,
                    model="frozen-model", base_url="https://unit.invalid/v1",
                    source_sha256={"core.py": ablation.sha256(source)})
    ablation.write_json(tmp_path / "protocol.json", protocol)
    for name, variant in conditions.items():
        run = tmp_path / "runs" / name
        run.mkdir(parents=True)
        selection = rows if name == "E0" else rows[:4]
        tools = dict(inspect=bool(variant["inspect"]), measure=bool(variant["measure"]),
                     category_inspection_required=bool(variant["guard"]))
        policy = dict(successful_tool_budget=True, dag_monitor_repair_limit=6, max_decision_rounds=3,
                      paper_ablation=True, stagnation_rounds=3,
                      evidence_tools=tools, dag_monitor_enabled=bool(variant["monitor"]),
                      policy_annealing_enabled=bool(variant["annealing"]))
        if variant["annealing"]:
            policy["policy_annealing_schedule"] = "same"
        scenes = {row["scene"] for row in selection}
        manifest = dict(selection_sha256=full_hash if name == "E0" else subset_hash, rows=selection,
                        evaluation_policy="single_pass", code_sha256=protocol["source_sha256"],
                        models=dict(EVIGROUND_MODEL=protocol["model"], EVIGROUND_BASE_URL=protocol["base_url"]),
                        review_limit=12, policy=policy, scene_root="/fixed",
                        scene_sha256={scene: "scenehash" for scene in scenes}, query_syntax={},
                        api=dict(provider="openai", api_slot_dir=str(run / ".api_slots")),
                        categories=dict(gate=dict(top_k=variant["top_k"]),
                                        source_predictions_sha256="categoryhash", source_config_sha256="config",
                                        files={scene: f"table-top{variant['top_k']}" for scene in scenes}))
        ablation.write_json(run / "manifest.json", manifest)
        outcomes = []
        for item in selection:
            key = item["csv_row"]
            error = name == "E4" and key == 4
            predicted_id = item["target_id"] if (name == "E0" and key in (1, 2, 5)) or key == 2 else None
            evaluation = dict(**item, predicted_id=predicted_id, category_top_k=variant["top_k"],
                              correct=predicted_id == item["target_id"])
            case = run / f"q{key:05d}"
            case.mkdir()
            if error:
                evaluation["error"] = "transport"
            else:
                candidate_ids = [key] if name != "E5" else [2]
                evaluation["category_candidate_recall"] = key in candidate_ids
                trace = dict(interface="multimodal_react_dag_monitor" if variant["monitor"] else "multimodal_react",
                             react_evidence_policy=tools, react_available_actions=[
                                 action for action in ("inspect", "measure") if tools[action]] + ["finish"],
                             policy_annealing_enabled=bool(variant["annealing"]),
                             react_actions=[{"action": "finish"}], react_decision_calls=3 if key == 1 else 1,
                             max_decision_rounds=3, react_budget={"accounting": "decision_rounds", "max_decision_calls": 3},
                             paper_finish_checks=[dict(predicted_id=key, before_final_verification=True,
                                                       rejected_unverified_condition=key == 1 and name == "E0")])
                if name == "E0":
                    trace["dag_monitor_history"] = [
                        dict(plan={"nodes": [{"id": "n", "status": "completed"}]},
                             invalidated_node_ids=[], reactivated_target_ids=[]),
                        dict(plan={"nodes": [{"id": "n", "status": "pending"}]},
                             invalidated_node_ids=["n"] if key == 1 else [],
                             reactivated_target_ids=[key] if key in (1, 3) else []),
                    ]
                proofs = {"query": item["query"], "gt_categories_supplied_to_model": False,
                          "query_target_id_supplied_to_model": False}
                ablation.write_json(case / "prediction.json", dict(**proofs, predicted_id=predicted_id,
                    category_top_k=variant["top_k"], category_target_ids=candidate_ids, active_trace=trace,
                    category_input={"table_sha256": manifest["categories"]["files"][item["scene"]]}))
                ablation.write_json(case / "run.json", dict(**proofs, model=protocol["model"], active_trace=trace,
                    parsed_query={"Attributes": ["color"] if key == 1 else [], "Relations": ["near"] if key != 1 else []},
                    stage_timings_s={"load_categories": 10, "parse_query": key, "react_grounding": 1},
                    cost=dict(prompt_tokens=None if key == 3 else key * 10, completion_tokens=key,
                              inspect_attempts=1, measure_attempts=2, online_latency_complete=True)))
            ablation.write_json(case / "evaluation.json", evaluation)
            outcomes.append(evaluation)
        ablation.write_json(run / "results.json", {"results": outcomes, "summary": {
            "complete": True, "processed": len(selection), "selected_total": len(selection),
            "pending": 0, "correct": sum(row["correct"] for row in outcomes)}})
    return tmp_path


def test_paper_summary_uses_paired_subset_and_respects_missing_observations(study):
    result = ablation.summarize(study)
    e0, _, _, _, e4, e5 = result["metrics"]
    assert result["e0_full_source_rows"] == 5
    assert e0["correct"] == 2
    assert e4["correct"] == 1 and e4["errors"] == 1 and e4["abstentions"] == 2
    assert result["paired_comparisons"]["E1"]["easy"]["left_minus_right_pp"] == 50
    assert e5["candidate_coverage_pct"] == 25
    baseline = result["diagnostics"]["E0"]
    assert baseline["premature_submission"]["cases"] == 1
    assert baseline["premature_submission"]["assessable"] == 4
    assert baseline["decision_limit"]["cases"] == 1
    assert baseline["prompt_tokens"] == dict(mean=70 / 3, observed=3, missing=1)
    assert baseline["online_latency_s"]["p95"] == pytest.approx(4.85)
    assert baseline["dag_reopened"]["triggered_samples"] == 1
    assert baseline["candidates_restored"]["correct_after_trigger"] == 1
    assert result["diagnostics"]["E1"]["paired"]["left_only_correct"] == 1
    assert result["diagnostics"]["E2"]["paired"]["queries"] == 3
    assert result["diagnostics"]["E4"]["premature_submission"]["unassessable"] == 1
    assert (study / "ablation_results.csv").is_file()


def test_paper_summary_rejects_changed_controls(study):
    manifest = study / "runs/E1/manifest.json"
    payload = json.loads(manifest.read_text())
    payload["policy"]["max_decision_rounds"] = 4
    ablation.write_json(manifest, payload)
    with pytest.raises(ValueError, match="E1: variant switches or shared budget mismatch"):
        ablation.summarize(study)


def test_paper_summary_rejects_changed_snapshot(study):
    (study / "source/eviground/core.py").write_text("# Edited after evaluation\n")
    with pytest.raises(ValueError, match="Frozen inference source changed"):
        ablation.summarize(study)


def test_reuse_main_run_freezes_external_e0_and_reports_fallback(study, tmp_path):
    main_run = (study / "runs/E0").rename(tmp_path / "main-run")
    manifest_path = main_run / "manifest.json"
    protocol_path = study / "protocol.json"
    export = tmp_path / "category-export"
    export.mkdir()
    manifest = ablation.read(manifest_path)
    protocol = ablation.read(protocol_path)
    protocol.update(scene_root=manifest["scene_root"], prediction_export=str(export))
    ablation.write_json(protocol_path, protocol)
    for filename, field, token in (("predictions.json", "source_predictions_sha256", "categoryhash"),
                                   ("config.json", "source_config_sha256", "config")):
        path = export / filename
        path.write_text(token)
        for directory in [main_run, *(study / f"runs/E{i}" for i in range(1, 6))]:
            path_manifest = directory / "manifest.json"
            settings = ablation.read(path_manifest)
            settings["categories"][field] = ablation.sha256(path)
            ablation.write_json(path_manifest, settings)

    case = main_run / "q00003"
    prediction = ablation.read(case / "prediction.json")
    prediction.update(fallback_id=3, final_predicted_id=3)
    ablation.write_json(case / "prediction.json", prediction)
    evaluation = ablation.read(case / "evaluation.json")
    evaluation.update(fallback_id=3, final_predicted_id=3, fallback_used=True,
                      fallback_correct=True, correct_with_fallback=True)
    ablation.write_json(case / "evaluation.json", evaluation)
    result_path = main_run / "results.json"
    outcomes = ablation.read(result_path)
    outcomes["results"][2] = evaluation
    ablation.write_json(result_path, outcomes)

    reuse_main_run(study, main_run)
    subset = ablation.read(study / "e0_subset.json")
    assert [row["csv_row"] for row in subset["results"]] == [1, 2, 3, 4]
    summary = ablation.summarize(study)
    assert summary["e0_source"]["directory"] == str(main_run)
    e0 = summary["metrics"][0]
    assert e0["correct"] == 2 and e0["correct_with_fallback"] == 3
    assert summary["paired_comparisons_with_fallback"]["E1"]["overall"]["left_minus_right_pp"] == 50

    result_path.write_text(result_path.read_text() + "\n")
    with pytest.raises(ValueError, match="Frozen E0 results changed"):
        ablation.summarize(study)
