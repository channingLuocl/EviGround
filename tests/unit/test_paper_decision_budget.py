"""Offline round-limit, stagnation and finish tests for the paper protocol."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eviground.api import client
from eviground.api.response_schemas import obj, TEXT
from eviground.grounding import react
from eviground.grounding.settings import settings
from tests.helpers import parsed, response


PAPER = {
    "EVIGROUND_PAPER_ABLATION": "1", "EVIGROUND_MAX_DECISION_ROUNDS": "3",
    "EVIGROUND_STAGNATION_ROUNDS": "3", "EVIGROUND_DAG_MONITOR_ENABLED": "0",
    "EVIGROUND_DAG_WIRE_FORMAT": "snapshot", "EVIGROUND_PROMPT_PROFILE": "standard",
    "EVIGROUND_POLICY_ANNEALING_ENABLED": "1",
    "EVIGROUND_CATEGORY_INSPECTION_REQUIRED": "0",
    "EVIGROUND_INSPECT_ENABLED": "1", "EVIGROUND_MEASURE_ENABLED": "1",
}


def action(name, target=None, checks=()):
    return {
        "action": name, "predicted_id": target, "reason": "test action",
        "evidence": ([{"source_quote": "the chair", "object_ids": [target], "observation": "chair"}]
                     if target is not None else []),
        "unresolved": ["unknown"] if name == "finish" and target is None else [],
        "focus_ids": [] if name == "finish" else [1], "frame": None,
        "context": None, "azimuth_deg": None, "elevation_deg": None,
        "condition_checks": list(checks),
    }


class PaperDecisionBudgetTests(unittest.TestCase):
    def ground(self, replies, **options):
        objects = [{"bbox_id": i, "target": "chair", "bbox_3d": [i, 0, 1, 1, 1, 1]}
                   for i in (1, 2)]
        views = [{"image": "overview"}, {"image": "top"}]
        trace = {"steps": [], "internal_usage": {"render": 0, "compute": 0, "visual_check": 0}}
        with (TemporaryDirectory() as out, patch.dict(os.environ, {**PAPER, **options}),
              patch("eviground.rendering.overview.scene_views", return_value=views),
              patch.object(react, "image_part", side_effect=lambda p: {"image": p}),
              patch.object(react, "chat", side_effect=[
                  x if isinstance(x, Exception) else response(x) for x in replies
              ]) as chat):
            result = react.ground("the chair", parsed(), objects, objects, np.zeros((2, 3)),
                                  np.zeros((2, 3)), np.arange(2), Path(out), [], trace, 1)
        return result, trace, chat.call_args_list

    def test_cap_includes_repair_and_final_round(self):
        malformed = client.APIError("bad schema", diagnostic={"failure_kind": "response_schema"})
        result, trace, calls = self.ground([malformed, action("measure"), action("finish")])
        self.assertIsNone(result["predicted_id"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(trace["react_budget"]["decision_calls"], 3)
        self.assertEqual(trace["react_budget"]["repair_calls"], 1)
        self.assertEqual(trace["termination_cause"], "budget_exhausted")
        self.assertFalse(trace["paper_finish_checks_assessable"])
        self.assertEqual(calls[-1].kwargs["response_schema"]["schema"]["properties"]["action"]["enum"], ["finish"])
        self.assertEqual(trace["policy_annealing_history"][-1]["progress"], 1)

    def test_plain_react_can_finish_with_verified_unique_target(self):
        checks = [{"condition_id": "q0", "target_id": i, "evidence_id": "initial", "verdict": verdict}
                  for i, verdict in ((1, "supports"), (2, "rules_out"))]
        result, trace, _ = self.ground([action("finish", 1, checks)])
        self.assertEqual(result["predicted_id"], 1)
        self.assertFalse(trace["paper_finish_checks"][0]["rejected_unverified_condition"])

    def test_stagnation_uses_single_finish_round_and_records_early_attempt(self):
        result, trace, calls = self.ground([action("finish", 1), action("finish", 1)],
                                           EVIGROUND_STAGNATION_ROUNDS="1")
        self.assertIsNone(result["predicted_id"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(trace["termination_cause"], "stagnation")
        self.assertEqual([e["before_final_verification"] for e in trace["paper_finish_checks"]], [True, False])
        self.assertTrue(all(e["rejected_unverified_condition"] for e in trace["paper_finish_checks"]))
        self.assertEqual(calls[-1].kwargs["response_schema"]["schema"]["properties"]["action"]["enum"], ["finish"])

    def test_monitor_uses_same_deadline_and_records_incomplete_verification(self):
        from tests.unit.test_dag_monitor import plan

        dag = plan()
        for node in dag["nodes"]:
            node["source_quotes"] = ["the chair"]
            node["bound_object_ids"] = [1, 2]
        late_dag = {**dag, "current_node_id": "verify"}
        result, trace, calls = self.ground([
            {**action("finish", 1), "monitor": dag},
            {**action("finish", 1), "monitor": late_dag},
        ], EVIGROUND_DAG_MONITOR_ENABLED="1", EVIGROUND_MAX_DECISION_ROUNDS="2")
        self.assertIsNone(result["predicted_id"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(trace["react_budget"]["decision_calls"], 2)
        self.assertEqual(trace["termination_cause"], "budget_exhausted")
        self.assertTrue(all(e["rejected_unverified_condition"] for e in trace["paper_finish_checks"]))
        self.assertEqual([e["before_final_verification"] for e in trace["paper_finish_checks"]], [True, False])

    def test_paper_action_has_no_hidden_schema_retry(self):
        payload = {"choices": [{"message": {"content": '{"incorrect":"yes"}'}, "finish_reason": "stop"}]}
        transport = SimpleNamespace(ok=True, status_code=200, headers={},
                                    text=json.dumps(payload), json=lambda: payload)
        with (TemporaryDirectory() as slots, patch.dict(os.environ, {
            **PAPER, "EVIGROUND_MODEL": "test-model", "EVIGROUND_API_KEY": "synthetic",
            "EVIGROUND_BASE_URL": "https://example.invalid/v1", "EVIGROUND_API_SLOT_DIR": slots
        }), patch.object(client.requests, "post", return_value=transport) as post):
            with self.assertRaisesRegex(client.APIError, "schema"):
                client.chat([{"role": "user", "content": "test"}], json_mode=True,
                            response_schema={"name": "react_action", "strict": True, "schema": obj({"action": TEXT})})
            self.assertEqual(post.call_count, 1)

    def test_paper_bound_is_manifested(self):
        with patch.dict(os.environ, PAPER):
            self.assertEqual(settings()["max_decision_rounds"], 3)
        with patch.dict(os.environ, {**PAPER, "EVIGROUND_MAX_DECISION_ROUNDS": "0"}):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                settings()
