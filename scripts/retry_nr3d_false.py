"""Rerun a frozen set of previously incorrect Nr3D predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from eviground.cli import ground
from eviground.evaluation import reporting
from eviground.evaluation.run_storage import ensure_run_writable, write_json
from nr3d_low_cost import ROUTES, install, load_keys


def read(path):
    return json.loads(path.read_bytes())


def choose_rows(manifest, baseline, supplement):
    rows = {r["csv_row"]: r for r in manifest["rows"]}
    scored = {r["csv_row"]: r for r in baseline["results"]}
    if len(rows) != len(manifest["rows"]) or len(scored) != len(baseline["results"]) or rows.keys() != scored.keys():
        raise ValueError("The baseline must score each selected row exactly once")
    if baseline.get("summary", {}).get("complete") is not True or supplement.keys() - rows.keys():
        raise ValueError("Use a complete baseline and its matching supplements")
    correct, failed = 0, []
    for key, row in rows.items():
        result = scored[key]
        if any(row[field] != result[field] for field in ("scene", "target_id")):
            raise ValueError(f"Baseline identity mismatch for q{key:05d}")
        if key in supplement:
            extra = supplement[key]
            prediction = extra["predicted_id"]
            if (result["predicted_id"] is not None or result.get("error")
                    or type(prediction) is not int or extra["correct"] is not (prediction == row["target_id"])):
                raise ValueError(f"Invalid supplement for q{key:05d}")
        else:
            prediction = result.get("final_predicted_id", result.get("predicted_id"))
            if result.get("correct_with_fallback", result["correct"]) is not (prediction == row["target_id"]):
                raise ValueError(f"Invalid saved score for q{key:05d}")
        if prediction == row["target_id"]:
            correct += 1
        else:
            failed.append(row)
    return correct, failed


def run_worker(command, **kwargs):
    return subprocess.run(
        [command[0], "-B", str(Path(__file__).resolve()), "--routed-worker", *command[3:]], **kwargs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("E2", "E3"), required=True)
    for name in ("manifest", "baseline", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, help="Committed E2 abstention supplement directory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    ensure_run_writable(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".retry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, output)


def run(args, output):
    protocol = read(args.protocol)
    variant = protocol["conditions"][args.group]
    e2 = args.group == "E2"
    if (variant["top_k"] != (5 if e2 else 1) or variant["annealing"] != (0 if e2 else 1)):
        raise ValueError("Expected revised ablation numbering and settings")
    manifest_bytes, baseline_bytes = args.manifest.read_bytes(), args.baseline.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    baseline_sha = hashlib.sha256(baseline_bytes).hexdigest()
    if manifest_sha != protocol["subset_sha256"]:
        raise ValueError("Wrong frozen Nr3D subset")
    supplement = {}
    if args.supplement:
        if not e2:
            raise ValueError("The prior E2 supplement applies only to E2")
        receipt = read(args.supplement / "selection.json")
        if receipt["formal_results_sha256"]["E2"] != baseline_sha:
            raise ValueError("The supplement belongs to a different E2 baseline")
        keys = receipt["csv_rows"]["E2"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            extra = list(pool.map(read, (args.supplement / "E2" / f"q{key:05d}" / "evaluation.json"
                                         for key in keys)))
        if [row["csv_row"] for row in extra] != keys or len(set(keys)) != len(keys):
            raise ValueError("Unmatched or duplicate E2 supplement")
        supplement = dict(zip(keys, extra, strict=True))
    provenance = {
        "group": args.group,
        "baseline_sha256": baseline_sha,
        "manifest_sha256": manifest_sha,
        "supplement_sha256": hashlib.sha256(json.dumps(supplement, sort_keys=True).encode()).hexdigest(),
        "commit": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"], text=True).strip(),
        "variant": variant,
        "force_final_prediction": True,
        "fixed_decision_priorities": e2,
        "routes": ROUTES,
        "metric": "known_error_recovery",
    }
    command = output / "selection.json"
    if command.exists() and read(command) != provenance:
        raise ValueError("Retry inputs changed; use a fresh output directory")
    manifest = json.loads(manifest_bytes)
    correct, failed = choose_rows(manifest, json.loads(baseline_bytes), supplement)
    total = len(manifest["rows"])
    selected = output / "wrong_rows.json"
    if not command.exists():
        write_json(selected, {**manifest, "rows": failed})
        write_json(command, provenance)
    elif read(selected) != {**manifest, "rows": failed}:
        raise ValueError("Frozen retry selection changed")
    print(f"{args.group}: baseline {correct}/{total}; retrying only {len(failed)} incorrect rows", flush=True)
    if not failed:
        return
    if not args.prepare_only:
        load_keys()
    for key in list(os.environ):
        if key.startswith(("EVIGROUND_", "SEEGROUND_")):
            del os.environ[key]
    rounds = str(protocol["max_decision_calls"])
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1", EVIGROUND_API_PROVIDER="openai",
        EVIGROUND_API_KEY="nr3d-routed", EVIGROUND_MODEL=ROUTES["image"]["model"],
        EVIGROUND_BASE_URL=ROUTES["image"]["base_url"], EVIGROUND_ENABLE_THINKING="0",
        EVIGROUND_OPENAI_TOKEN_PARAMETER="max_tokens", EVIGROUND_OPENAI_TEMPERATURE="0",
        EVIGROUND_CONTEXT_LIMIT="131072", EVIGROUND_SYNTAX_BACKEND="spacy",
        EVIGROUND_PAPER_ABLATION="1", EVIGROUND_MAX_DECISION_ROUNDS=rounds,
        EVIGROUND_FORCE_FINAL_PREDICTION="1", EVIGROUND_FIXED_DECISION_PRIORITIES=str(int(e2)),
        EVIGROUND_STAGNATION_ROUNDS=str(protocol["stagnation_rounds"]),
        EVIGROUND_SUCCESSFUL_TOOL_BUDGET="1", EVIGROUND_DAG_REPAIR_LIMIT=rounds,
        EVIGROUND_DECISION_MAX_TOKENS="4000",
        EVIGROUND_DAG_MONITOR_ENABLED=str(variant["monitor"]),
        EVIGROUND_POLICY_ANNEALING_ENABLED=str(variant["annealing"]),
        EVIGROUND_INSPECT_ENABLED=str(variant["inspect"]),
        EVIGROUND_MEASURE_ENABLED=str(variant["measure"]),
        EVIGROUND_CATEGORY_INSPECTION_REQUIRED=str(variant["guard"]),
    )
    retry_output = output / "run"
    sys.argv = [sys.argv[0], "--manifest", str(selected), "--scene-root", protocol["scene_root"],
                "--predictions", protocol["prediction_export"], "--output", str(retry_output),
                "--category-top-k", str(variant["top_k"]), "--review-limit", rounds,
                "--workers", str(args.workers), "--api-concurrency", str(args.workers)]
    ground.subprocess = SimpleNamespace(run=run_worker, STDOUT=subprocess.STDOUT)
    if args.prepare_only:
        sys.argv.append("--prepare-only")
    original_report = reporting.report

    def report_progress(directory, results, selected_total, **kwargs):
        report = original_report(directory, results, selected_total, **kwargs)
        recovered = sum(row.get("correct_with_fallback") is True for row in results)
        count = len(results)
        summary = dict(
            baseline_sha256=provenance["baseline_sha256"], baseline_correct=correct,
            rerun_selected=len(failed), rerun_processed=count, rerun_recovered=recovered,
            baseline_total=total, correct_after_retry=correct + recovered,
            pct_after_retry=100 * (correct + recovered) / total,
            strict_correct=sum(row["correct"] for row in results),
            final_predictions=sum(row["final_predicted_id"] is not None for row in results),
            technical_failures=sum(bool(row.get("error")) for row in results),
            mean_decision_rounds=sum(row["decision_calls"] for row in results) / count if count else None,
            reached_round_limit=sum(row["decision_calls"] == int(rounds) for row in results),
        )
        write_json(output / "summary.json", summary)
        if count:
            print(f"\n{args.group} recovered {recovered}/{count}; "
                  f"combined {correct + recovered}/{total} ({summary['pct_after_retry']:.2f}%)", flush=True)
        return report

    reporting.report = report_progress
    ground.main()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--routed-worker"]:
        del sys.argv[1]
        install(load_keys())
        ground.main()
    else:
        main()
