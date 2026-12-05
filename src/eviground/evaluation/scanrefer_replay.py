"""Replace a verified ScanRefer miss cohort while keeping the full-set score."""

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from eviground.evaluation.metrics import bbox_iou_3d
from eviground.evaluation.run_storage import write_json


def replace_bytes(path, data, mode=0o600):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), mode & 0o777)
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class ScanReferReplay:
    def __init__(self, archive, output, selection, scene_root):
        self.archive = archive
        self.backup = output / "archive.before-replay.json"
        self.receipt = output / "merge_summary.json"
        current = archive.read_bytes()
        self.original = self.backup.read_bytes() if self.backup.exists() else current
        self.original_sha256 = hashlib.sha256(self.original).hexdigest()
        self.done = current != self.original
        if self.done:
            if not self.receipt.is_file() or (
                json.loads(self.receipt.read_text()).get("merged_sha256")
                != hashlib.sha256(current).hexdigest()
            ):
                raise ValueError("ScanRefer archive changed after this replay was started")
            return

        self.document = json.loads(self.original)
        baseline = self.document["results"]
        self.old = {r["csv_row"]: r for r in baseline}
        selected = {r["csv_row"]: r for r in selection["rows"]}
        if (selection.get("dataset") != "scanrefer" or not baseline
                or len(baseline) != len(self.old) or len(selected) != len(selection["rows"])
                or selected.keys() != self.old.keys()
                or self.document["summary"].get("total") != len(baseline)
                or self.document["summary"].get("primary_iou_threshold") != 0.25):
            raise ValueError("Archive and full ScanRefer manifest must contain identical unique row IDs")

        self.rows = []
        gt_by_scene = {}
        for row in selection["rows"]:
            old = self.old[row["csv_row"]]
            if (row.get("dataset") != "scanrefer" or type(row["csv_row"]) is not int
                    or any(old[key] != row[key] for key in ("scene", "target_id"))
                    or type(old.get("correct_at_025")) is not bool
                    or old.get("correct") is not old["correct_at_025"]
                    or type(old.get("correct_at_050")) is not bool):
                raise ValueError(f"Archive disagrees with the manifest at row {row['csv_row']}")
            if old["correct_at_025"]:
                continue
            scene = row["scene"]
            if Path(scene).name != scene or scene in (".", ".."):
                raise ValueError(f"Invalid ScanRefer scene: {scene}")
            if scene not in gt_by_scene:
                gt_by_scene[scene] = {
                    obj["bbox_id"]: obj["bbox_3d"] for obj in json.loads(
                        (scene_root / scene / "objects_gt.json").read_text()
                    )
                }
            if old["target_bbox_3d"] != gt_by_scene[scene].get(row["target_id"]):
                raise ValueError(f"Target box changed at ScanRefer row {row['csv_row']}")
            self.rows.append(row)

        self.selected = {r["csv_row"]: r for r in self.rows}
        self.correct = sum(r["correct_at_025"] for r in baseline)
        self.replacements = {}
        self.failures = set()
        if self.rows and not self.backup.exists():
            replace_bytes(self.backup, self.original)

    def update(self, result):
        row_id = result["csv_row"]
        if any(result.get(key) != value for key, value in self.selected[row_id].items()):
            raise ValueError(f"Evaluation inputs differ from the ScanRefer manifest at q{row_id:05d}")
        old = self.old[row_id]
        previous = self.replacements.get(row_id, old)
        rounds = result.get("decision_calls")
        if result.get("error"):
            self.failures.add(row_id)
            self.replacements.pop(row_id, None)
            current = old
            outcome = f"技术失败 ({result.get('error_stage') or '阶段未知'})，保留旧分"
        else:
            current = self.replacement(result, old, rounds)
            self.failures.discard(row_id)
            self.replacements[row_id] = current
            outcome = "答对，替换旧分" if current["correct"] else "答错，替换旧分"
        change = current["correct"] - previous["correct"]
        self.correct += change
        badge, color = {-1: ("↓ −1", 31), 0: ("— 0", 33), 1: ("↑ +1", 32)}[change]
        if sys.stdout.isatty():
            badge = f"\x1b[{color}m{badge}\x1b[0m"
        print(
            f"q{row_id:05d} | 主流程 ID {json.dumps(result.get('predicted_id'))} | "
            f"主循环 {rounds if type(rounds) is int else '未知'} 轮 | "
            f"兜底 ID {json.dumps(result.get('fallback_id'))} | "
            f"最终 ID {json.dumps(result.get('final_predicted_id'))} | {badge} | {outcome}",
            flush=True,
        )
        self.progress()

    def progress(self):
        total = len(self.old)
        done = len(self.replacements)
        failed = len(self.failures)
        print(f"补测进度 {done + failed}/{len(self.rows)} | 已替换 {done} 条 | "
              f"合并准确率 {self.correct}/{total} = {self.correct / total:.2%} | 技术失败 {failed} 条",
              flush=True)

    @staticmethod
    def replacement(result, old, rounds):
        row_id = result["csv_row"]
        path = Path(result["prediction_path"])
        data = json.loads(path.read_text())
        run = json.loads(path.with_name("run.json").read_text())
        primary, fallback = result["predicted_id"], result["fallback_id"]
        final = primary if primary is not None else fallback
        box = data["bbox_3d"] if primary is not None else data["fallback_bbox_3d"]
        if (
            type(rounds) is not int or rounds < 0
            or run.get("execution_complete") is not True or run.get("error")
            or run.get("query") != result["query"] or data.get("query") != result["query"]
            or data.get("gt_categories_supplied_to_model") is not False
            or data.get("query_target_id_supplied_to_model") is not False
            or sum(c["stage"] == "react_decision" for c in run["calls"]) != rounds
            or (primary is not None and fallback is not None)
            or any(obj is not None and type(obj) is not int for obj in (primary, fallback, final))
            or (final is None) != (box is None)
            or data.get("predicted_id") != primary or data.get("fallback_id") != fallback
            or result["final_predicted_id"] != final
        ):
            raise ValueError(f"Incomplete or inconsistent ScanRefer trace at q{row_id:05d}")
        iou = bbox_iou_3d(box, old["target_bbox_3d"]) if box is not None else 0.0
        if result["iou_3d_with_fallback"] != iou or result["correct_with_fallback"] is not (iou >= 0.25):
            raise ValueError(f"Final ScanRefer score disagrees with the archived ground truth at q{row_id:05d}")
        return {
            **old, "predicted_id": final, "predicted_bbox_3d": box, "iou_3d": iou,
            "correct": iou >= 0.25, "correct_at_025": iou >= 0.25, "correct_at_050": iou >= 0.5,
        }

    def publish(self):
        if self.replacements.keys() != self.selected.keys() or self.failures:
            raise ValueError("仍有补测未通过。重新执行同一命令可继续补跑。")
        rows = [self.replacements.get(r["csv_row"], r) for r in self.document["results"]]
        total = len(rows)
        correct25 = sum(r["correct_at_025"] for r in rows)
        correct50 = sum(r["correct_at_050"] for r in rows)
        summary = {
            **self.document["summary"], "correct": correct25, "accuracy": correct25 / total,
            "correct_at_025": correct25, "accuracy_at_025": correct25 / total,
            "correct_at_050": correct50, "accuracy_at_050": correct50 / total,
        }
        merged = {**self.document, "summary": summary, "results": rows}
        content = (json.dumps(merged, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if self.archive.is_symlink() or self.archive.read_bytes() != self.original:
            raise ValueError("ScanRefer archive changed while the replay was running")
        write_json(self.receipt, {
            "archive": str(self.archive), "backup": str(self.backup),
            "archive_before_sha256": self.original_sha256,
            "merged_sha256": hashlib.sha256(content).hexdigest(),
            "replaced": len(self.replacements), **summary,
        })
        replace_bytes(self.archive, content, mode=self.archive.stat().st_mode)
        if self.archive.read_bytes() != content:
            raise ValueError("ScanRefer archive read-back failed")
        print(f"合并完成 | IoU@0.25 {correct25}/{total} = {correct25 / total:.2%} | "
              f"IoU@0.5 {correct50}/{total} = {correct50 / total:.2%} | {self.archive}", flush=True)
