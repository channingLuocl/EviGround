"""Evidence-state features, trigger priority and policy masks."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eviground.grounding.settings import policy_mode, settings, state_coverage
from eviground.grounding.state_policy import (
    MODES, allowed_actions, allowed_focus_ids, choose, features, guidance,
)


class StatePolicyTests(unittest.TestCase):
    def test_mode_override_and_legacy_switch(self):
        rows = [
            ({}, "off"),
            ({"EVIGROUND_POLICY_ANNEALING_ENABLED": "1"}, "linear"),
            ({"EVIGROUND_POLICY_MODE": " AUTO ", "EVIGROUND_POLICY_ANNEALING_ENABLED": "0"}, "off"),
            ({"EVIGROUND_POLICY_MODE": "off", "EVIGROUND_POLICY_ANNEALING_ENABLED": "1"}, "off"),
            ({"EVIGROUND_POLICY_MODE": "linear", "EVIGROUND_POLICY_ANNEALING_ENABLED": "0"}, "linear"),
            ({"EVIGROUND_POLICY_MODE": " STATE ", "EVIGROUND_POLICY_ANNEALING_ENABLED": "1"}, "state"),
        ]
        for env, mode in rows:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(policy_mode(), mode)
                policy = settings()
                self.assertEqual(policy["policy_annealing_enabled"], mode == "linear")
                self.assertEqual("policy_annealing_schedule" in policy, mode == "linear")
                self.assertEqual("state_coverage" in policy, mode == "state")
                if mode == "state":
                    self.assertEqual(policy["policy_mode"], mode)
                    self.assertEqual(policy["state_coverage"], 0.6)

    def test_invalid_mode_and_coverage(self):
        with patch.dict(os.environ, {"EVIGROUND_POLICY_MODE": "other"}, clear=True):
            with self.assertRaisesRegex(ValueError, "EVIGROUND_POLICY_MODE"):
                policy_mode()
        for raw in ("high", "nan", "inf", "-0.01", "1.01"):
            with self.subTest(raw=raw), patch.dict(os.environ, {"EVIGROUND_STATE_COVERAGE": raw}):
                with self.assertRaisesRegex(ValueError, "EVIGROUND_STATE_COVERAGE"):
                    state_coverage()

    def test_features_use_current_dag_and_most_recent_monitor_event(self):
        state = {"active_target_ids": [2, 3], "ready_node_ids": ["pending"],
                 "task_dag": {"nodes": [{"status": "completed"}, {"status": "pending"}]},
                 "unavailable_evidence_actions": [{"action": "inspect"}], "required_inspection_ids": [2]}
        monitor = SimpleNamespace(history=[{"reactivated_target_ids": [3]}, {}])
        self.assertEqual(features(state, monitor, 2, 5, 2, 1), {
            "progress": 0.5, "n_active": 2, "n_ready": 1, "n_pending": 1, "coverage": 0.5,
            "conflict": False, "stagnant": 1, "remaining_tools": 2, "repeated": True,
            "top1_inspected": False,
        })
        for key in ("invalidated_node_ids", "reopened_completed_node_ids", "reactivated_target_ids"):
            with self.subTest(key=key):
                monitor.history[-1] = {key: ["item"]}
                self.assertTrue(features(state, monitor, 2, 5, 2, 1)["conflict"])
        monitor.history[-1] = {}
        self.assertTrue(features({**state, "discarded_exclusions": [{}]}, monitor, 2, 5, 2, 1)["conflict"])

    def test_initial_features_with_no_plan(self):
        state = {"allowed_target_ids": [1, 2, 3], "task_dag": None}
        result = features(state, None, 0, 1, 0, 0)
        self.assertEqual((result["progress"], result["coverage"], result["n_active"], result["n_pending"]),
                         (0, 0, 3, 0))
        self.assertTrue(result["top1_inspected"])
        self.assertFalse(result["repeated"])

    def test_triggers_follow_priority_and_thresholds(self):
        base = {"n_active": 3, "n_ready": 0, "coverage": 0.6, "conflict": False,
                "stagnant": 0, "remaining_tools": 5, "top1_inspected": True}
        cases = [
            ({"conflict": True, "coverage": 1, "n_active": 1}, ("REVISE", "conflicting_evidence")),
            ({"coverage": 1, "n_active": 1, "remaining_tools": 0}, ("FINISH", "verified_target")),
            ({"coverage": 1, "n_active": 1, "top1_inspected": False}, ("VERIFY", "few_active_targets")),
            ({"n_active": 2, "coverage": 0.25, "stagnant": 3}, ("VERIFY", "few_active_targets")),
            ({"n_ready": 1, "coverage": 0.25}, ("VERIFY", "ready_conditions")),
            ({"coverage": 0.59, "remaining_tools": 0}, ("EXPLORE", "low_coverage")),
            ({"stagnant": 3, "remaining_tools": 0}, ("FINALIZE", "stagnation")),
            ({"remaining_tools": 0}, ("FINALIZE", "tool_budget_exhausted")),
            ({"stagnant": 2}, ("VERIFY", "default_verification")),
        ]
        env = {"EVIGROUND_STATE_COVERAGE": "0.6", "EVIGROUND_STAGNATION_ROUNDS": "3"}
        with patch.dict(os.environ, env):
            for updates, expected in cases:
                with self.subTest(updates=updates):
                    self.assertEqual(choose({**base, **updates}), expected)
        with patch.dict(os.environ, {"EVIGROUND_STATE_COVERAGE": "0.8"}):
            self.assertEqual(choose(base), ("EXPLORE", "low_coverage"))
        with patch.dict(os.environ, {**env, "EVIGROUND_STAGNATION_ROUNDS": "2"}):
            self.assertEqual(choose({**base, "stagnant": 2}), ("FINALIZE", "stagnation"))

    def test_actions_preserve_enabled_tools_and_terminal_modes_mask_them(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                expected = ["finish"] if mode in ("FINISH", "FINALIZE") else ["measure", "finish"]
                self.assertEqual(allowed_actions(mode, ["measure", "finish"]), expected)
                self.assertIn(mode, guidance(mode))
                if mode != "VERIFY":
                    self.assertIsNone(allowed_focus_ids(mode, {}))

    def test_verification_focus_keeps_active_and_unresolved_condition_objects(self):
        def node(name, status, ids, deps=(), conditions=(), kind="relation"):
            return {"id": name, "kind": kind, "status": status, "bound_object_ids": ids,
                    "depends_on": deps, "condition_ids": conditions}

        bindings = [{"category": category, "candidates": [{"id": oid}]}
                    for category, oid in (("red desk", 5), ("shelf", 9), ("lamp", 10))]
        state = {
            "allowed_target_ids": [1, 2, 3], "active_target_ids": [2, 3],
            "task_dag": {"nodes": [node("first", "completed", [4]),
                                   node("parent", "completed", [6], ["first"]),
                                   node("other", "completed", [8], conditions=["q2"]),
                                   node("next", "pending", [7], ["parent"], ["q1"]),
                                   node("verify", "pending", [], ["other", "next"], ["q0"], "verification")]},
            "monitor_requirements": [{"id": "q1", "condition": "relation:between",
                                      "reference_role": {"categories": ["desk", "shelf"]}},
                                     {"id": "q2", "condition": "appearance",
                                      "reference_role": {"category": "lamp"}}],
            "reference_category_bindings": bindings,
        }
        self.assertEqual(allowed_focus_ids("VERIFY", state), [2, 3, 4, 5, 6, 7, 9])
        self.assertEqual(allowed_focus_ids("VERIFY", {**state, "task_dag": None}), [2, 3, 5, 9, 10])


if __name__ == "__main__":
    unittest.main()
