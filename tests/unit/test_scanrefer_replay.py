import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from eviground.cli import ground
from eviground.evaluation.run_storage import write_json


class ScanReferReplayTests(TestCase):
    def test_retry_then_merge_preserves_archive_and_uses_final_boxes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, output, manifest = root / "archive.json", root / "run", root / "manifest.json"
            scene = root / "scenes" / "scene"
            scene.mkdir(parents=True)
            box = [0, 0, 0, 1, 1, 1]
            selected = [
                dict(csv_row=i, dataset="scanrefer", scene="scene", target_id=10,
                     ann_id=str(i), query=f"description {i}", unique=False)
                for i in range(3)
            ]
            write_json(manifest, {"dataset": "scanrefer", "rows": selected})
            write_json(scene / "objects_gt.json", [{"bbox_id": 10, "bbox_3d": box}])
            for name in ("scene.npz", "scene_instances.json"):
                (scene / name).touch()
            historical = [
                dict(csv_row=i, scene="scene", target_id=10, predicted_id=10 if i == 0 else None,
                     correct=i == 0, correct_at_025=i == 0, correct_at_050=i == 0,
                     iou_3d=float(i == 0), predicted_bbox_3d=box if i == 0 else None,
                     target_bbox_3d=box)
                for i in range(3)
            ]
            write_json(archive, {"summary": {"total": 3, "primary_iou_threshold": 0.25}, "results": historical})
            original = archive.read_bytes()
            calls = []

            def run(row, scene_root, output, top_k, review_limit):
                row_id = row["csv_row"]
                case = output / f"q{row_id:05d}"
                case.mkdir(parents=True, exist_ok=True)
                saved = case / "evaluation.json"
                if saved.exists():
                    return json.loads(saved.read_text())
                calls.append((row_id, output.name))
                result = {**row, "predicted_id": None, "correct": False}
                if row_id == 1 and output.name != "2":
                    result.update(error="mock technical failure", error_stage="react_decision", decision_calls=1)
                else:
                    final_id, rounds = (0, 1) if row_id == 1 else (None, 0)
                    path = case / "prediction.json"
                    write_json(path, dict(query=row["query"], predicted_id=None, fallback_id=final_id,
                                          fallback_bbox_3d=box if final_id is not None else None,
                                          gt_categories_supplied_to_model=False,
                                          query_target_id_supplied_to_model=False))
                    write_json(case / "run.json", dict(query=row["query"], execution_complete=True,
                                                     calls=[{"stage": "react_decision"}] * rounds))
                    result.update(fallback_id=final_id, final_predicted_id=final_id, decision_calls=rounds,
                                  correct_with_fallback=final_id is not None,
                                  iou_3d_with_fallback=float(final_id is not None), prediction_path=str(path))
                write_json(saved, result)
                return result

            command = ["eviground", "--manifest", str(manifest), "--predictions", str(root),
                       "--scene-root", str(scene.parent), "--output", str(output),
                       "--workers", "1", "--scanrefer-replay-archive", str(archive)]
            with (patch("sys.argv", command), patch.object(ground, "run_case", side_effect=run),
                  patch.object(ground, "prepare_tables", return_value={}), patch("builtins.print") as log):
                with self.assertRaisesRegex(ValueError, "仍有补测未通过"):
                    ground.main()
                self.assertEqual(archive.read_bytes(), original)
                ground.main()
                ground.main()
            self.assertEqual(calls, [(1, "run"), (2, "run"), (1, "1"), (1, "2")])
            self.assertEqual((output / "archive.before-replay.json").read_bytes(), original)
            current = json.loads(archive.read_bytes())
            self.assertEqual(current["results"][0], historical[0])
            self.assertEqual(current["results"][1]["predicted_id"], 0)
            self.assertEqual(current["results"][2], historical[2])
            self.assertEqual(current["summary"]["correct_at_025"], 2)
            self.assertEqual(current["summary"]["correct_at_050"], 2)
            lines = [str(call.args[0]) for call in log.call_args_list if call.args]
            self.assertTrue(any("技术失败 (react_decision)，保留旧分" in line for line in lines))
            self.assertTrue(any("主循环 0 轮" in line for line in lines))
            self.assertTrue(any("最终 ID 0 | ↑ +1 | 答对，替换旧分" in line for line in lines))
            self.assertTrue(any("合并准确率 2/3 = 66.67%" in line for line in lines))
