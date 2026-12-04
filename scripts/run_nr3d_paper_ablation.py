"""Run five paired Nr3D ablations using outputs from the full main experiment."""

import argparse
from collections import defaultdict
import fcntl
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from prepare_ablation_subset import allocate, stratum


ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/queries/nr3d_val.json"
SUBSET_SIZE = 1500
SEED = 20261104
COMPLETE = dict(monitor=1, annealing=1, inspect=1, measure=1, top_k=5, guard=1)
CONDITIONS = {
    "E0": dict(COMPLETE, name="Full EviGround"),
    "E1": dict(COMPLETE, name="Without supplementary inspection", inspect=0, guard=0),
    "E2": dict(COMPLETE, name="Without conditional measurement", measure=0),
    "E3": dict(COMPLETE, name="Plain ReAct without Monitor or task DAG", monitor=0),
    "E4": dict(COMPLETE, name="Without policy annealing", annealing=0),
    "E5": dict(COMPLETE, name="Top-1 category coverage", top_k=1, guard=0),
    "ST": dict(COMPLETE, name="State-triggered policy", annealing=0, policy_mode="state"),
}


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(content)
        temp.replace(path)
    return hashlib.sha256(content).hexdigest()


def json_bytes(document):
    return (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode()


def freeze_study(args):
    study = args.study
    full_bytes = FULL.read_bytes()
    full = json.loads(full_bytes)
    rows = full["rows"]
    if len(rows) != 7805 or len({row["csv_row"] for row in rows}) != 7805:
        raise ValueError("Expected the full set of 7,805 unique Nr3D descriptions")
    grouped = defaultdict(list)
    for row in rows:
        grouped[stratum(row)].append(row)
    allocation = allocate({key: len(group) for key, group in grouped.items()}, SUBSET_SIZE)
    rng = random.Random(SEED)
    subset_rows = sorted(
        (row for key in sorted(grouped) for row in rng.sample(
            sorted(grouped[key], key=lambda item: item["csv_row"]), allocation[key])),
        key=lambda item: item["csv_row"],
    )
    subset = {**full, "rows": subset_rows, "sampling": {
        "method": "proportional Easy/Hard × Dep./Indep. strata across the full validation set",
        "seed": SEED,
        "strata": {key: {"full": len(grouped[key]), "selected": allocation[key]} for key in allocation},
    }}
    full_sha = freeze(study / "nr3d_val.json", full_bytes)
    subset_sha = freeze(study / "nr3d_subset_1500.json", json_bytes(subset))
    selected = {row["csv_row"] for row in subset_rows}
    pilot = [row for row in sorted(rows, key=lambda item: item["csv_row"]) if row["csv_row"] not in selected][:2]
    freeze(study / "pilot.json", json_bytes({**full, "rows": pilot}))
    source = ROOT / "src/eviground"
    package = study / "source/eviground"
    source_sha = {}
    for file in sorted(source.rglob("*.py")):
        if file.name.startswith(("test_", "._")):
            continue
        relative = file.relative_to(source)
        source_sha[relative.as_posix()] = freeze(package / relative, file.read_bytes())
    if {p.relative_to(package).as_posix() for p in package.rglob("*.py") if not p.name.startswith("._")} != set(source_sha):
        raise ValueError("Frozen source snapshot has extra files")
    freeze(study / "protocol.json", json_bytes({
        "model": args.model,
        "base_url": args.base_url,
        "max_decision_calls": args.rounds,
        "review_limit": args.rounds,
        "repair_limit": args.rounds,
        "stagnation_rounds": 3,
        "workers": args.workers,
        "temperature": 0,
        "thinking_enabled": True,
        "scene_root": str(args.scenes.resolve()),
        "prediction_export": str(args.predictions.resolve()),
        "conditions": CONDITIONS,
        "full_manifest_sha256": full_sha,
        "subset_sha256": subset_sha,
        "source_sha256": source_sha,
    }))


def reuse_main_run(study, main_run):
    from eviground.categories.hypotheses import sha256
    from summarize_nr3d_paper_ablation import inputs, audit_run, main_run_inputs

    try:
        source = main_run_inputs(main_run)
        protocol, full, subset = inputs(study)
        manifest, results = audit_run(main_run, "E0", protocol, full, protocol["full_manifest_sha256"], None)
        prediction_export = Path(protocol["prediction_export"])
        if manifest["scene_root"] != protocol["scene_root"] or any(
            manifest["categories"][field] != sha256(prediction_export / name)
            for field, name in (("source_predictions_sha256", "predictions.json"),
                                ("source_config_sha256", "config.json"))
        ):
            raise ValueError("E0 scene inputs or category export differ from the ablation inputs")
        if main_run_inputs(main_run) != source:
            raise ValueError("E0 changed during validation")
        freeze(study / "e0_source.json", json_bytes(source))
        freeze(study / "e0_subset.json", json_bytes({"source": source, "results": [results[key] for key in subset]}))
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot reuse E0 from {main_run}: {exc}") from exc
    print(f"E0 | Reused {len(subset)} results from {main_run}", flush=True)
    return protocol, subset, manifest


def condition_environment(args, variant, key, source):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIGROUND_", "SEEGROUND_"))}
    env.update({
        "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHON_DOTENV_DISABLED": "1", "EVIGROUND_API_PROVIDER": "openai",
        "EVIGROUND_MODEL": args.model, "EVIGROUND_BASE_URL": args.base_url, "EVIGROUND_API_KEY": key,
        "EVIGROUND_ALLOW_HTTP": "1" if args.base_url.startswith("http://") else "0",
        "EVIGROUND_ENABLE_THINKING": "1", "EVIGROUND_THINKING_TOKEN_FLOOR": "8192",
        "EVIGROUND_OPENAI_TOKEN_PARAMETER": "max_completion_tokens", "EVIGROUND_OPENAI_TEMPERATURE": "0",
        "EVIGROUND_CONTEXT_LIMIT": "131072", "EVIGROUND_SYNTAX_BACKEND": "spacy",
        "EVIGROUND_PAPER_ABLATION": "1", "EVIGROUND_MAX_DECISION_ROUNDS": str(args.rounds),
        "EVIGROUND_STAGNATION_ROUNDS": "3", "EVIGROUND_SUCCESSFUL_TOOL_BUDGET": "1",
        "EVIGROUND_DAG_REPAIR_LIMIT": str(args.rounds), "EVIGROUND_DECISION_MAX_TOKENS": "4000",
        "EVIGROUND_DAG_MONITOR_ENABLED": str(variant["monitor"]),
        "EVIGROUND_POLICY_ANNEALING_ENABLED": str(variant["annealing"]),
        "EVIGROUND_POLICY_MODE": variant.get("policy_mode", "auto"),
        "EVIGROUND_INSPECT_ENABLED": str(variant["inspect"]),
        "EVIGROUND_MEASURE_ENABLED": str(variant["measure"]),
        "EVIGROUND_CATEGORY_INSPECTION_REQUIRED": str(variant["guard"]),
    })
    return env


def condition_command(args, variant, manifest, output):
    return [sys.executable, "-B", "-u", "-m", "eviground.cli.ground",
            "--manifest", str(manifest), "--predictions", str(args.predictions),
            "--scene-root", str(args.scenes), "--output", str(output),
            "--category-top-k", str(variant["top_k"]), "--review-limit", str(args.rounds),
            "--workers", str(args.workers), "--api-concurrency", str(args.workers)]


def run_group(args, group, key, reference=None):
    variant = CONDITIONS[group]
    output = args.study / ("pilot" if args.pilot else "runs") / group
    manifest_name = ("pilot.json" if args.pilot else
                     "nr3d_val.json" if group == "E0" else "nr3d_subset_1500.json")
    env = condition_environment(args, variant, key, args.study / "source")
    command = condition_command(args, variant, args.study / manifest_name, output)
    print(f"{group} | {variant['name']} | {manifest_name} | {output}", flush=True)
    manifest_path = output / "manifest.json"
    if args.prepare_only or (reference and not manifest_path.is_file()):
        subprocess.run([*command, "--prepare-only"], cwd=ROOT, env=env, check=True)
    if reference:
        from summarize_nr3d_paper_ablation import audit_manifest

        protocol, subset, main_manifest = reference
        audit_manifest(json.loads(manifest_path.read_text()), group, protocol, subset,
                       protocol["subset_sha256"], main_manifest)
    if not args.prepare_only:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.pilot:
        summary = json.loads((output / "results.json").read_text())["summary"]
        if not summary["complete"] or summary["errors"]:
            raise ValueError(f"{group} technical pilot failed; inspect {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "scenes", "predictions"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--rounds", type=int, required=True, help="Shared hard limit T")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--main-run", type=Path, help="Completed full E0 directory; defaults to STUDY/runs/E0")
    parser.add_argument("--condition", choices=CONDITIONS, action="append",
                        help="Default: E1–E5 (E0–E5 for pilot). Select ST explicitly.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Freeze and verify inputs without model calls")
    mode.add_argument("--pilot", action="store_true", help="Run two technical cases outside the ablation subset")
    args = parser.parse_args()
    if args.rounds < 1 or args.workers < 1:
        parser.error("--rounds and --workers must be positive")
    for name in ("study", "scenes", "predictions"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    defaults = tuple(f"E{i}" for i in range(0 if args.pilot else 1, 6))
    groups = tuple(dict.fromkeys(args.condition or defaults))
    if not args.pilot and "E0" in groups and (groups != ("E0",) or args.main_run):
        parser.error("Create the main run with --condition E0 alone; pass --main-run to reuse it for E1–E5 or ST")
    args.study.mkdir(parents=True, exist_ok=True)
    with (args.study / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_study(args)
        reference = None
        if not args.pilot and "E0" not in groups and (not args.prepare_only or args.main_run):
            main_run = args.main_run
            receipt = args.study / "e0_source.json"
            if main_run is None and receipt.is_file():
                main_run = Path(json.loads(receipt.read_text())["directory"])
            reference = reuse_main_run(args.study, (main_run or args.study / "runs/E0").expanduser().resolve())
        key = "" if args.prepare_only else getpass("Nr3D API Key: ").strip()
        if not args.prepare_only and not key:
            parser.error("An API key is required for inference")
        for group in groups:
            run_group(args, group, key, reference)


if __name__ == "__main__":
    main()
