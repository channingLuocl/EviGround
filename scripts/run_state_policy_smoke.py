"""Run a 20-query Nr3D smoke test and verify off-policy compatibility."""

import argparse
from collections import Counter
from getpass import getpass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
from zipfile import ZipFile

from run_nr3d_paper_ablation import (
    CONDITIONS, FULL, ROOT, SEED, condition_command, condition_environment, freeze, json_bytes,
)


BASELINE = "fe71594d2710e44587473e8115b082647bbb4dcc"
SMOKE_SIZE = 20
FINGERPRINT_SIZE = 5
RUNS = {"baseline_off": "E4", "E2_off": "E4", "E0_linear": "E0", "ST": "ST"}
PREDICTION_FIELDS = (
    "predicted_id", "bbox_3d", "fallback_id", "fallback_bbox_3d",
    "final_predicted_id", "final_bbox_3d", "abstention_reason",
)


def install_fingerprint_capture(output):
    """Capture the decision request at the same call site in both revisions."""
    from eviground.grounding import react

    chat = react.chat
    path = output / "decision_fingerprints.jsonl"
    path.write_text("")

    def capture(messages, **options):
        text_parts = [part["text"] for part in messages[-1]["content"] if part["type"] == "text"]
        fingerprints = dict(
            system_sha256=sha256(messages[0]["content"].encode()).hexdigest(),
            model_state_sha256=sha256(text_parts[0].encode()).hexdigest(),
            controller_feedback_sha256=sha256(json_bytes(text_parts[1:])).hexdigest(),
            action_schema_sha256=sha256(json_bytes(options["response_schema"]["schema"])).hexdigest(),
            request_sha256=sha256(json_bytes(dict(messages=messages, **options))).hexdigest(),
        )
        with path.open("a") as handle:
            handle.write(json.dumps(fingerprints) + "\n")
        return chat(messages, **options)

    react.chat = capture


def run_smoke(args, manifest, key, scratch):
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", BASELINE, "src", "pyproject.toml"], cwd=ROOT,
    )
    baseline = scratch / "baseline"
    with ZipFile(BytesIO(archive)) as source:
        source.extractall(baseline)
    hooks = scratch / "hooks"
    hooks.mkdir()
    # The batch entry point launches each query in a new Python interpreter.
    (hooks / "sitecustomize.py").write_text(
        "import sys\n"
        "if '--worker' in sys.argv:\n"
        "    try:\n"
        "        from pathlib import Path\n"
        "        from run_state_policy_smoke import install_fingerprint_capture\n"
        "        install_fingerprint_capture(Path(sys.argv[sys.argv.index('--output') + 1]))\n"
        "    except Exception as exc:\n"
        "        raise SystemExit('Cannot install decision fingerprint capture') from exc\n"
    )
    shared = args.output / "category_inputs"
    for name, condition in RUNS.items():
        root = baseline if name == "baseline_off" else ROOT
        output = args.output / name
        variant = CONDITIONS[condition]
        env = condition_environment(args, variant, key, root / "src")
        env["PYTHONPATH"] = os.pathsep.join(map(str, (hooks, root / "src", ROOT / "scripts")))
        command = condition_command(args, variant, manifest, output)
        command += ["--category-cache", str(shared)]
        if args.prepare_only:
            command.append("--prepare-only")
        print(f"{name} | {output}", flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)


def read_smoke_run(output, ids):
    results = json.loads((output / "results.json").read_text())
    rows = {row["csv_row"]: row for row in results["results"]}
    if not results["summary"]["complete"] or rows.keys() != set(ids):
        raise ValueError(f"Incomplete smoke selection: {output}")
    fingerprints, predictions, errors = {}, {}, []
    mode_counts = Counter()
    blocked_requests = 0
    for row_id in ids:
        case = output / f"q{row_id:05d}"
        if rows[row_id].get("error"):
            errors.append(row_id)
            continue
        prediction = json.loads((case / "prediction.json").read_text())
        run = json.loads((case / "run.json").read_text())
        trace = run["active_trace"]
        fingerprints[row_id] = [json.loads(line) for line in
                                (case / "decision_fingerprints.jsonl").read_text().splitlines()]
        if len(fingerprints[row_id]) != sum(call["stage"] == "react_decision" for call in run["calls"]):
            raise ValueError(f"Incomplete request capture: {case}")
        predictions[row_id] = {field: prediction[field] for field in PREDICTION_FIELDS}
        mode_counts.update(trace.get("mode_counts", {}))
        blocked_requests += len(trace.get("blocked_requests", []))
    (output / "predictions.json").write_bytes(json_bytes(predictions))
    return dict(predictions=predictions, fingerprints=fingerprints, technical_errors=errors,
                mode_counts=dict(mode_counts), blocked_requests=blocked_requests)


def gate_report(output, ids):
    runs = {name: read_smoke_run(output / name, ids) for name in RUNS}
    baseline, current = runs["baseline_off"], runs["E2_off"]
    fingerprint_ids = [row for row in ids if baseline["fingerprints"].get(row)][:FINGERPRINT_SIZE]
    different_requests = [row for row in fingerprint_ids
                          if baseline["fingerprints"][row] != current["fingerprints"].get(row)]
    different_predictions = [row for row in ids if row not in baseline["predictions"]
                             or baseline["predictions"][row] != current["predictions"].get(row)]
    return dict(
        baseline_commit=BASELINE, off_condition="E2 in design; E4 in frozen paper runner",
        gate_b=dict(passed=len(fingerprint_ids) == FINGERPRINT_SIZE and not different_requests,
                    rows=fingerprint_ids, mismatches=different_requests),
        gate_c=dict(passed=not different_predictions, rows=ids, mismatches=different_predictions),
        runs=runs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scenes", "predictions", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=FULL)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--rounds", default=19, type=int)
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--prepare-only", action="store_true", help="Verify inputs without inference")
    args = parser.parse_args()
    if min(args.rounds, args.workers) < 1:
        parser.error("--rounds and --workers must be positive")
    for name in ("scenes", "predictions", "output", "manifest"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    data = json.loads(args.manifest.read_text())
    rows = sorted(data["rows"], key=lambda row: row["csv_row"])
    if len(rows) < SMOKE_SIZE or len({row["csv_row"] for row in rows}) != len(rows):
        parser.error(f"Expected at least {SMOKE_SIZE} uniquely indexed queries")
    rows = sorted(random.Random(SEED).sample(rows, SMOKE_SIZE), key=lambda row: row["csv_row"])
    manifest = args.output / "nr3d_smoke_20.json"
    freeze(manifest, json_bytes({**data, "rows": rows}))
    key = ""
    if not args.prepare_only:
        key = os.getenv("EVIGROUND_API_KEY", "").strip() or getpass("Nr3D API Key: ").strip()
        if not key:
            parser.error("An API key is required for inference")
    with tempfile.TemporaryDirectory(prefix="eviground-smoke-") as temporary:
        run_smoke(args, manifest, key, Path(temporary))
    if not args.prepare_only:
        report = gate_report(args.output, [row["csv_row"] for row in rows])
        report_path = args.output / "gate_report.json"
        report_path.write_bytes(json_bytes(report))
        print(report_path)
        if (not report["gate_b"]["passed"] or not report["gate_c"]["passed"]
                or any(run["technical_errors"] for run in report["runs"].values())):
            raise SystemExit("Smoke or compatibility checks failed. Inspect gate_report.json.")


if __name__ == "__main__":
    main()
