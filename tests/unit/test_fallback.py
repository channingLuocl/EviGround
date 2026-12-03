"""Terminal fallback never modifies a strict prediction, DAG, evidence or candidates."""

from copy import deepcopy
import unittest

from eviground.grounding.fallback import failure_outcome, terminal_outcome


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.objects = [dict(bbox_id=i, bbox_3d=[i, 0, 1, 1, 1, 1], target='chair',
            category_hypotheses=[dict(category='chair', rank=1)]) for i in (17, 23)]
        self.parsed = dict(Target=['chair'])

    def result(self, prediction, candidates=None, *, force=False):
        original = deepcopy((prediction, self.objects, self.parsed))
        outcome = terminal_outcome(prediction, self.objects,
                                  self.objects if candidates is None else candidates, self.parsed, force=force)
        self.assertEqual((prediction, self.objects, self.parsed), original)
        self.assertFalse(outcome['fallback']['monitor_verified'])
        return outcome

    def test_strict_answer_is_not_overwritten(self):
        outcome = self.result(dict(predicted_id=23))
        self.assertIsNone(outcome['fallback_id'])
        self.assertEqual(outcome['final_predicted_id'], 23)
        self.assertIsNone(outcome['abstention_reason'])

    def test_category_scores_break_ties_without_a_supported_geometry_rule(self):
        for obj, score in zip(self.objects, (0.2, 0.8)):
            obj['category_hypotheses'][0]['score'] = score
        outcome = self.result(dict(predicted_id=None))
        self.assertEqual(outcome['final_predicted_id'], 23)
        self.assertIsNone(outcome['fallback']['geometry_rule'])

    def test_geometric_ranking_only_uses_legal_targets_and_enabled_measurement(self):
        self.parsed['Relations'] = [dict(relation='nearest', target_category='chair', anchor_category='table')]
        candidates = list(self.objects)
        self.objects.append(dict(bbox_id=24, bbox_3d=[24, 0, 1, 1, 1, 1], target='table',
            category_hypotheses=[dict(category='table', rank=1)]))
        outcome = self.result(dict(predicted_id=None), candidates)
        self.assertEqual(outcome['final_predicted_id'], 23)
        self.assertEqual(outcome['fallback']['geometry_rule'], 'nearest')

        trace = dict(react_evidence_policy={'measure': False})
        outcome = self.result(dict(predicted_id=None, active_trace=trace), candidates)
        self.assertEqual(outcome['final_predicted_id'], 17)
        self.assertIsNone(outcome['fallback']['geometry_rule'])

        trace = dict(dag_monitor_final_plan=self.plan(excluded=(23,)))
        outcome = self.result(dict(predicted_id=None, active_trace=trace), candidates)
        self.assertEqual(outcome['final_predicted_id'], 17)

    def test_tallest_uses_box_height_instead_of_elevation(self):
        self.objects[0]['bbox_3d'][2] = 5
        self.objects[1]['bbox_3d'][5] = 2
        self.parsed.update(source_query='the tallest chair',
            Attributes=[dict(category='chair', role='target', phrase='tallest')])
        outcome = self.result(dict(predicted_id=None))
        self.assertEqual(outcome['final_predicted_id'], 23)
        self.assertEqual(outcome['fallback']['geometry_rule'], 'tallest')

    def test_no_evidence_is_explicitly_prior_only(self):
        outcome = self.result(dict(predicted_id=None))
        self.assertEqual(outcome['fallback_id'], 17)
        self.assertTrue(outcome['fallback']['prior_only'])
        self.assertEqual(outcome['fallback']['evidence_ids'], [])
        self.assertFalse(outcome['autonomous_closed_loop'])

    def test_empty_category_pool_selects_a_real_scene_object(self):
        self.assertIsNone(self.result(dict(predicted_id=None), [])['final_predicted_id'])
        outcome = self.result(dict(predicted_id=None), [], force=True)
        self.assertEqual(outcome['abstention_reason'], 'category_filter_empty')
        self.assertEqual(outcome['final_predicted_id'], 17)
        self.assertTrue(outcome['fallback']['category_filter_relaxed'])

    def test_empty_frontend_and_technical_failures_do_not_invent_objects(self):
        outcome = terminal_outcome(dict(predicted_id=None), [], [], self.parsed)
        self.assertEqual(outcome['abstention_reason'], 'frontend_empty')
        self.assertIsNone(outcome['fallback_id'])
        self.assertEqual(failure_outcome('load_categories')['abstention_reason'], 'input_failure')
        self.assertEqual(failure_outcome('react_decision')['abstention_reason'], 'service_failure')

    def test_technical_failure_selects_scene_object_and_retains_recovery_history(self):
        trace = dict(dag_monitor_history=[dict(reactivated_target_ids=[23])])
        outcome = failure_outcome('react_decision', trace, objects=self.objects, force=True)
        self.assertEqual(outcome['final_predicted_id'], 17)
        self.assertEqual(outcome['abstention_reason'], 'service_failure')
        self.assertTrue(outcome['fallback']['recovery_attempted'])
        self.assertTrue(outcome['fallback']['recovery_succeeded'])

    def plan(self, excluded=(), pending=True):
        return dict(nodes=[dict(id='condition', status='completed', excluded_target_ids=list(excluded),
            bound_object_ids=[23], condition_ids=['c1'], evidence_ids=['observation_1'], conclusion='measured'),
            dict(id='final', status='pending' if pending else 'completed', excluded_target_ids=[],
                 bound_object_ids=[23], condition_ids=[], evidence_ids=[], conclusion='')])

    def test_observed_evidence_and_registered_claims_outrank_category_prior(self):
        trace = dict(dag_monitor_final_plan=self.plan(), react_observations=[
            dict(tool='measure', evidence_id='observation_1', focus_ids=[23])])
        outcome = self.result(dict(predicted_id=None, active_trace=trace))
        self.assertEqual(outcome['fallback_id'], 23)
        self.assertEqual(outcome['fallback']['evidence_ids'], ['observation_1'])

    def test_failed_evidence_and_future_ids_do_not_support_ranking(self):
        trace = dict(dag_monitor_final_plan=self.plan(), react_observations=[
            dict(tool='measure', evidence_id='observation_1', focus_ids=[23], error='failed')])
        outcome = self.result(dict(predicted_id=None, active_trace=trace))
        self.assertEqual(outcome['fallback_id'], 17)
        self.assertTrue(outcome['fallback']['prior_only'])

    def test_reliable_exclusions_and_all_excluded_pool_are_respected(self):
        trace = dict(dag_monitor_final_plan=self.plan(excluded=(17, 23)), react_actions=[
            dict(action='finish', predicted_id=23)])
        outcome = self.result(dict(predicted_id=None, active_trace=trace))
        self.assertEqual(outcome['abstention_reason'], 'all_candidates_excluded')
        self.assertIsNone(outcome['final_predicted_id'])
        outcome = self.result(dict(predicted_id=None, active_trace=trace), force=True)
        self.assertEqual(outcome['final_predicted_id'], 23)
        self.assertEqual(outcome['fallback']['source'], 'pre_exclusion_pool')
        self.assertFalse(outcome['fallback']['category_filter_relaxed'])

    def test_unverified_nonempty_proposal_is_separate_from_completed_protocol(self):
        trace = dict(dag_monitor_final_plan=self.plan(), react_actions=[dict(action='finish', predicted_id=23)])
        outcome = self.result(dict(predicted_id=None, active_trace=trace))
        self.assertEqual(outcome['fallback_id'], 23)
        self.assertEqual(outcome['abstention_reason'], 'protocol_incomplete')
        self.assertEqual(outcome['fallback']['unresolved'], ['final'])
        self.assertFalse(outcome['autonomous_closed_loop'])


if __name__ == '__main__':
    unittest.main()
