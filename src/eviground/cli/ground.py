"""Frozen category hypotheses -> local grounding; evaluation never enters workers."""

from eviground.paths import PACKAGE_ROOT, source_files
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from eviground.categories.hypotheses import prepare_tables, sha256
from eviground.paths import ROOT
from eviground.evaluation.run_storage import ensure_run_writable, write_json


def save_manifest(path, settings):
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(
            "Run inputs/code/settings changed; choose a fresh --output directory"
        )
    if not path.exists():
        if (path.parent / "results.json").exists() or any(path.parent.glob("q[0-9]*")):
            raise ValueError(
                "Output has results without a matching run manifest; choose a fresh directory"
            )
        write_json(path, settings)


def run_case(row, scene_root, output, top_k, review_limit):
    from eviground.evaluation.reporting import evaluate
    from eviground.evaluation.metrics import bbox_iou_3d

    table = top_k
    directory = output / f"q{row['csv_row']:05d}"
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / "evaluation.json"
    if saved.exists():
        result = json.loads(saved.read_text())
        if (
            any((result.get(k) != v for k, v in row.items()))
            or result["category_top_k"] != table
        ):
            raise ValueError("Cached evaluation belongs to different inputs")
        return result
    prediction, log = (directory / "prediction.json", directory / "console.log")
    try:
        if not prediction.exists():
            command = [
                sys.executable,
                "-m",
                "eviground.cli.ground",
                "--worker",
                "--scene-dir",
                str(scene_root / row["scene"]),
                "--query",
                row["query"],
                "--output",
                str(directory),
                "--category-top-k",
                str(top_k),
                "--review-limit",
                str(review_limit),
            ]
            with log.open("w") as handle:
                process = subprocess.run(
                    command, stdout=handle, stderr=subprocess.STDOUT
                )
            if process.returncode:
                raise ValueError(f"Worker failed ({process.returncode}); see {log}")
        boxes = {
            o["bbox_id"]: o["bbox_3d"]
            for o in json.loads((scene_root / row["scene"] / "objects_gt.json").read_text())
        }
        result = evaluate(row, prediction, log, table, gt_box=boxes[row["target_id"]])
        data = json.loads(prediction.read_text())
        if row.get("dataset") == "scanrefer":
            proposals = {
                o["bbox_id"]: o["bbox_3d"] for o in json.loads(
                    (scene_root / row["scene"] / "scene_instances.json").read_text()
                )
            }
            matching_ids = {
                oid for oid in data["category_target_ids"]
                if bbox_iou_3d(proposals[oid], boxes[row["target_id"]]) >= 0.25
            }
        else:
            matching_ids = {row["target_id"]} & set(data["category_target_ids"])
        result["category_candidate_recall"] = bool(matching_ids)
        result["category_candidate_count"] = len(data["category_target_ids"])
        ranks = [h["rank"] for binding in data.get("category_bindings", {}).get("targets", [])
                 if binding["bbox_id"] in matching_ids for h in binding.get("matched_hypotheses", [])]
        result["target_category_best_rank"] = min(ranks) if ranks else None
    except (ValueError, OSError, KeyError) as exc:
        from eviground.api.client import _redact

        run_path = directory / "run.json"
        run = json.loads(run_path.read_text()) if run_path.exists() else {}
        from eviground.grounding.recovery import actual_attempts
        from eviground.grounding.settings import settings as policy_settings
        from eviground.evaluation.reporting import trajectory_metrics
        from eviground.grounding.fallback import failure_outcome

        result = {
            **row,
            "category_top_k": table,
            "implementation_version": policy_settings()["version"],
            "api_attempts": sum((actual_attempts(c) for c in run.get("calls", []))),
            "pipeline_latency_s": run.get("pipeline_latency_s"),
            "call_usage": [c.get("usage") for c in run.get("calls", [])],
            "cost": run.get("cost", {}),
            "error_stage": run.get("error_stage"),
            **trajectory_metrics(run.get("active_trace", {})),
            "predicted_id": None,
            "correct": False,
            "iou_3d": 0.0,
            **failure_outcome(run.get('error_stage'), run.get('active_trace')),
            "fallback_used": False,
            "fallback_correct": None,
            "correct_with_fallback": False,
            "iou_3d_with_fallback": 0.0,
            "error": _redact(str(exc)),
            "log": str(log),
        }
    write_json(saved, result)
    return result


def main():
    parser = argparse.ArgumentParser(prog="eviground", description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/queries/nr3d_val.json"
    )
    parser.add_argument("--predictions", type=Path, required="--worker" not in sys.argv)
    parser.add_argument("--scene-root", type=Path, default=ROOT / "local_outputs")
    parser.add_argument("--proposal-policy", type=Path,
                        help="Optional predicted-mask duplicate suppression policy; no GT input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category-top-k", type=int, choices=(1, 5), default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--review-limit", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--scanrefer-replay-archive", type=Path,
                        help="Replay IoU@0.25 misses and replace this ScanRefer archive after validation")
    parser.add_argument("--category-cache", type=Path,
                        help="Shared immutable prepared category tables for both model runs")
    parser.add_argument("--expected-category-source",
                        help="Fail closed if the verified export is from a different frontend")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scene-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--query", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if (
        min(args.workers, args.api_concurrency, args.review_limit, args.limit or 1) < 1
        or args.limit == 0
    ):
        parser.error("limits, workers and concurrency must be positive")
    if args.worker:
        from eviground.grounding.pipeline import run_query

        run_query(
            args.scene_dir,
            args.query,
            args.output,
            top_k=args.category_top_k,
            review_limit=args.review_limit,
        )
        return
    if args.scanrefer_replay_archive and args.limit is not None:
        parser.error("Archive replay requires the complete miss cohort and does not accept --limit")
    with ExitStack() as stack:
        run_batch(args, stack)


def run_batch(args, stack):
    from eviground.grounding.settings import settings as policy_settings

    selection = json.loads(args.manifest.read_text())
    output = args.output.resolve()
    ensure_run_writable(output)
    output.mkdir(parents=True, exist_ok=True)
    replay = None
    rows = selection["rows"][: args.limit] if args.limit else selection["rows"]
    if args.scanrefer_replay_archive:
        import fcntl
        from eviground.evaluation.scanrefer_replay import ScanReferReplay

        archive = args.scanrefer_replay_archive.absolute()
        if archive.is_symlink() or not archive.is_file() or archive.resolve().is_relative_to(output):
            raise ValueError("ScanRefer replay requires a regular archive outside the run directory")
        for path in (output / ".replay.lock", archive.with_name(f".{archive.name}.replay.lock")):
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay = ScanReferReplay(archive, output, selection, args.scene_root)
        if replay.done or not replay.rows:
            print(f"ScanRefer 归档无需补测 | {archive}", flush=True)
            return
        rows = replay.rows
    if not rows or len({r["csv_row"] for r in rows}) != len(rows):
        raise ValueError("Need nonempty unique query selection")
    category_cache = args.category_cache or output / "category_inputs"
    os.environ["EVIGROUND_CATEGORY_ROOT"] = str(category_cache)
    os.environ["EVIGROUND_API_CONCURRENCY"] = str(args.api_concurrency)
    os.environ["EVIGROUND_API_SLOT_DIR"] = str(output / ".api_slots")
    scenes = {r["scene"] for r in rows}
    for scene in scenes:
        for name in ("scene.npz", "scene_instances.json", "objects_gt.json"):
            if not (args.scene_root / scene / name).is_file():
                raise ValueError(f"Missing local input: {scene}/{name}")
    categories = prepare_tables(
        args.predictions,
        args.scene_root,
        category_cache,
        scenes,
        args.category_top_k,
        proposal_policy=args.proposal_policy,
    )
    if args.expected_category_source and categories.get("category_source") != args.expected_category_source:
        raise ValueError("Category export does not match the required prediction frontend")
    from eviground.api.client import api_config_summary
    from eviground.query.query_syntax import syntax_settings
    from eviground.grounding.recovery import file_identity

    scene_hashes = {
        scene: file_identity(
            (
                args.scene_root / scene / name
                for name in ("scene.npz", "scene_instances.json", "objects_gt.json")
            )
        )
        for scene in sorted(scenes)
    }
    settings = {
        "version": policy_settings()["version"],
        "evaluation_policy": "single_pass",
        "selection_sha256": sha256(args.manifest),
        "rows": rows,
        "categories": categories,
        "scene_root": str(args.scene_root.resolve()),
        "scene_sha256": scene_hashes,
        "policy": policy_settings(),
        "review_limit": args.review_limit,
        "workers": args.workers,
        "query_syntax": syntax_settings(),
        "api": api_config_summary(),
        "service_record": json.loads(Path(os.environ['EVIGROUND_SERVICE_RECORD']).read_text())
            if os.getenv('EVIGROUND_SERVICE_RECORD') else None,
        "models": {
            key: os.getenv(key, "") for key in ("EVIGROUND_MODEL", "EVIGROUND_BASE_URL")
        },
        "code_sha256": {
            p.relative_to(PACKAGE_ROOT).as_posix(): sha256(p)
            for p in source_files()
            if not p.name.startswith(("test_", "._"))
        },
    }
    if replay:
        settings["replay_archive"] = {
            "path": str(replay.archive), "sha256": replay.original_sha256,
        }
    save_manifest(output / "manifest.json", settings)
    from eviground.evaluation.batch_progress import BatchProgress
    from eviground.evaluation.reporting import report

    run = partial(run_case, scene_root=args.scene_root, top_k=args.category_top_k,
                  review_limit=args.review_limit)
    results, pending, retry_dirs = [], [], {}
    for row in rows:
        row_id = row["csv_row"]
        saved = Path(f"q{row_id:05d}") / "evaluation.json"
        if (output / saved).exists():
            result = run(row, output=output)
            if replay and result.get("error"):
                attempt = 1
                while result.get("error"):
                    retry = output / "retry" / str(attempt)
                    if not (retry / saved).is_file():
                        retry_dirs[row_id] = retry
                        break
                    result = run(row, output=retry)
                    attempt += 1
            results.append(result)
        else:
            pending.append(row)
    report(output, results, len(rows), selection=rows)
    if args.prepare_only:
        print(
            f"Prepared {len(rows)} cases: {len(results)} cached, {len(pending)} pending; no inference started.",
            file=sys.stderr,
            flush=True,
        )
        return
    if replay:
        progress = replay
        for result in results:
            progress.update(result)
        if not results:
            progress.progress()
    else:
        progress = BatchProgress(len(rows), initial_results=results,
                                 metric_label="IoU@0.25" if selection.get("dataset") == "scanrefer" else "True")
    last_report = time.monotonic()
    from eviground.evaluation.runtime import observe_batch

    with observe_batch(output, lambda: len(results)), ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run, row, output=output) for row in pending]
        for future in as_completed(jobs):
            result = future.result()
            results.append(result)
            if time.monotonic() - last_report >= 30:
                report(output, results, len(rows), selection=rows)
                last_report = time.monotonic()
            progress.update(result)
        if replay and replay.failures:
            print(f"自动补跑 {len(replay.failures)} 条技术失败样本", flush=True)
            retries = {}
            for i, result in enumerate(results):
                row_id = result["csv_row"]
                if row_id in replay.failures:
                    retry = retry_dirs.get(row_id, output / "retry" / "1")
                    retries[pool.submit(run, replay.selected[row_id], output=retry)] = i
            for future in as_completed(retries):
                result = future.result()
                results[retries[future]] = result
                progress.update(result)
    summary = report(output, results, len(rows), selection=rows)
    summary["evaluation_policy"] = settings["evaluation_policy"]
    summary["category_candidate_recall"] = sum(
        (r.get("category_candidate_recall", False) for r in results)
    ) / len(rows)
    summary["category_candidate_recall_observed_queries"] = sum(
        ("category_candidate_recall" in r for r in results)
    )
    summary["target_category_rank_groups"] = {
        name: {
            "queries": len(group),
            "correct": sum((r["correct"] for r in group)),
            "accuracy": (
                sum((r["correct"] for r in group)) / len(group) if group else None
            ),
        }
        for name, group in (
            (
                "top1_match",
                [r for r in results if r.get("target_category_best_rank") == 1],
            ),
            (
                "top2_to_5_rescue",
                [
                    r
                    for r in results
                    if r.get("target_category_best_rank") in (2, 3, 4, 5)
                ],
            ),
        )
    }
    final = json.loads((output / "results.json").read_text())
    write_json(output / "results.json", {**final, "summary": summary})
    if replay:
        replay.publish()


if __name__ == "__main__":
    main()
