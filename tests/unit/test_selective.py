"""Independent paired scores, fixed denominators, tied curves and failed executions."""

import json
from pathlib import Path
import tempfile
import unittest

from eviground.evaluation.reporting import evaluate
from eviground.evaluation.selective import selective_summary, coverage_curve, export_selective
from eviground.evaluation.runtime import summarize_runtime


class SelectiveTests(unittest.TestCase):
    def test_fallback_resolves_technical_failure_but_preserves_incorrect_strict_answer(self):
        rows = [dict(predicted_id=1, correct=False, fallback_id=2, fallback_correct=True),
                dict(predicted_id=None, correct=False, fallback_id=2, fallback_correct=True),
                dict(predicted_id=None, correct=False, fallback_id=2, fallback_correct=True, error='OOM',
                     fallback=dict(policy='terminal-scene-pool-v3'))]
        value = selective_summary(rows, 5)
        self.assertEqual(value['strict']['accuracy'], 0)
        self.assertEqual(value['with_fallback']['accuracy'], .4)
        self.assertEqual(value['with_fallback']['coverage'], .6)
        self.assertEqual(value['fallback']['used'], 2)
        self.assertEqual(sum(v['count'] for v in value['refusal_causes'].values()), 2)

    def test_scanrefer_fallback_uses_geometry_in_independent_evaluator(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'prediction.json'
            data = dict(query='chair', category_top_k=5, gt_categories_supplied_to_model=False,
                query_target_id_supplied_to_model=False, predicted_id=None, bbox_3d=None,
                fallback_id=99, fallback_bbox_3d=[0, 0, 0, 1, 1, 1])
            path.write_text(json.dumps(data))
            row = dict(dataset='scanrefer', target_id=5, query='chair')
            result = evaluate(row, path, 'log', 5, gt_box=[0, 0, 0, 1, 1, 1])
            self.assertFalse(result['correct'])
            self.assertTrue(result['fallback_correct'])
            self.assertTrue(result['correct_with_fallback'])
            self.assertEqual(result['fallback_iou_3d'], 1)
            data.update(predicted_id=5, bbox_3d=[10, 0, 0, 1, 1, 1])
            path.write_text(json.dumps(data))
            result = evaluate(row, path, 'log', 5, gt_box=[0, 0, 0, 1, 1, 1])
            self.assertFalse(result['correct_with_fallback'])
            self.assertFalse(result['fallback_used'])

    def test_curve_groups_ties_and_keeps_unanswered_and_failures_in_denominator(self):
        rows = [dict(predicted_id=i, correct=i == 1, evidence_sufficiency=[0, 1, -2, 1]) for i in (1, 2)]
        rows += [dict(predicted_id=None), dict(predicted_id=3, error='failed', evidence_sufficiency=[1, 9, 0, 9])]
        curve = coverage_curve(rows, 5)
        self.assertEqual(len(curve['points']), 1)
        self.assertEqual(curve['points'][0]['answered_accuracy'], .5)
        self.assertEqual(curve['max_coverage'], .4)
        self.assertEqual(curve, coverage_curve(list(reversed(rows)), 5))

    def test_scanrefer_thresholds_keep_incorrect_strict_box_and_fill_only_nulls(self):
        rows = [dict(predicted_id=1, correct=False, iou_3d=.1, fallback_id=2, fallback_iou_3d=1),
                dict(predicted_id=None, fallback_id=3, fallback_correct=True, fallback_iou_3d=.3),
                dict(predicted_id=None, fallback_id=4, fallback_correct=True, fallback_iou_3d=.7)]
        value = selective_summary(rows, 4)
        self.assertEqual(value['with_fallback']['acc25'], .5)
        self.assertEqual(value['with_fallback']['acc50'], .25)

    def test_recovery_and_revision_rates_preserve_strict_correction_definition(self):
        rows = [dict(predicted_id=None, correct=False, fallback_id=1, fallback_correct=True,
            autonomous_closed_loop=False, fallback=dict(recovery_attempted=True, recovery_succeeded=True),
            cost=dict(revision_triggered=True)),
            dict(predicted_id=None, correct=False, fallback=dict(recovery_attempted=True, recovery_succeeded=False))]
        value = selective_summary(rows, 2)
        self.assertEqual(value['recovery']['candidate_recovery_rate'], .5)
        self.assertEqual(value['recovery']['closure_rate_after_recovery'], 0)
        self.assertEqual(value['recovery']['strict_accuracy_after_recovery'], 0)
        self.assertEqual(value['revision_with_fallback']['correction_success_rate_with_fallback'], 1)

    def test_empty_exports_unknown_accuracy_and_incomplete_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            value = export_selective(root, [], 16)
            self.assertIsNone(value['strict']['accuracy'])
            self.assertEqual(value['strict']['coverage'], 0)
            self.assertTrue((root / 'coverage_curves.csv').exists())
            directory = root / 'batch_executions'
            directory.mkdir()
            (directory / 'a.json').write_text(json.dumps(dict(complete=True, wall_time_s=10, processed_increment=2)))
            (directory / 'b.json').write_text(json.dumps(dict(complete=False)))
            (directory / 'a-gpu.jsonl').write_text(json.dumps(dict(error='no GPU')) + '\n{')
            runtime = summarize_runtime(root)
            self.assertEqual(runtime['throughput_samples_per_s'], .2)
            self.assertEqual(runtime['incomplete_executions'], 1)
            self.assertEqual(runtime['gpu_sample_errors'], 2)


if __name__ == '__main__':
    unittest.main()
