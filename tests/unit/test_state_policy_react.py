"""Exercise the state mask at the model boundary and before tool execution."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator, ValidationError
import numpy as np

from eviground.api.client import APIError
from eviground.grounding import react
from tests.helpers import parsed, response
from tests.unit.test_e2_prompt_fingerprint import PAPER, capture, reply


QUERY = "the chair closer to the table"


class StatePolicyReActTests(unittest.TestCase):
    def run_ground(self, chat, candidate_count=2, **env):
        categories = [(1, "chair"), (2, "chair"), (3, "table"), (4, "lamp")]
        if candidate_count == 3:
            categories.insert(2, (5, "chair"))
        objects = [
            {"bbox_id": oid, "target": category, "bbox_3d": [oid, 0, .5, 1, 1, 1],
             "category_hypotheses": [{"category": category, "rank": 1, "gap_from_top1": 0}]}
            for oid, category in categories
        ]
        views = [{"image": "initial.png", "kind": "overview"}]
        render = {"image": "inspection.png", "kind": "inspection", "marked_ids": [1, 2, 3]}
        trace = {"steps": [], "internal_usage": {"render": 0, "compute": 0, "visual_check": 0}}
        with (TemporaryDirectory() as out,
              patch.dict(os.environ, PAPER | {"EVIGROUND_POLICY_MODE": "state"} | env, clear=True),
              patch("eviground.rendering.overview.scene_views", return_value=views),
              patch("eviground.rendering.inspection.render_action", return_value=render),
              patch.object(react, "image_part", side_effect=lambda p: {"image": p}),
              patch.object(react, "chat", side_effect=chat),
              patch.object(react, "measure", wraps=react.measure) as measure):
            result = react.ground(QUERY, parsed(anchors=("table",)), objects, objects[:candidate_count],
                                  np.zeros((len(objects), 3)), np.zeros((len(objects), 3)),
                                  np.arange(len(objects)), Path(out), [], trace, 2)
        return result, trace, measure

    def test_exploration_mask_rejects_unrelated_focus_before_dag_or_tool(self):
        valid = json.loads(reply(QUERY, "measure", "initial")["_content"])
        invalid = {**valid, "focus_ids": [1, 4],
                   "frame": {"origin_ids": [3], "facing_ids": [4]}}
        finished = reply(QUERY, "finish", "observation_2")
        rounds = iter((response(invalid), response(valid), finished))

        def chat(messages, **kwargs):
            state = json.loads(messages[-1]["content"][0]["text"])
            if not state["observations"]:
                self.assertEqual(state["state_policy"]["mode"], "VERIFY")
                schema = Draft202012Validator(kwargs["response_schema"]["schema"])
                self.assertTrue(schema.is_valid(valid))
                self.assertFalse(schema.is_valid({**valid, "focus_ids": invalid["focus_ids"]}))
                self.assertFalse(schema.is_valid({**valid, "frame": invalid["frame"]}))
            return next(rounds)

        result, trace, measure = self.run_ground(chat)
        self.assertEqual(result["predicted_id"], 2)
        self.assertEqual(measure.call_count, 1)
        self.assertEqual(len(trace["dag_monitor_history"]), 2)
        self.assertEqual(trace["blocked_requests"], [{"step": 0, "mode": "VERIFY", "action": "measure",
                                                        "reason": "object_not_allowed", "object_ids": [4]}])
        self.assertEqual(sum(trace["mode_counts"].values()), 3)

    def test_round_limit_masks_tools_even_when_verify_trigger_wins(self):
        invalid = json.loads(reply(QUERY, "measure", "initial")["_content"])

        def chat(messages, **kwargs):
            self.assertIn("Available actions this round: finish.", messages[0]["content"])
            schema = Draft202012Validator(kwargs["response_schema"]["schema"])
            self.assertTrue(schema.is_valid(json.loads(reply(QUERY, "abstain", "initial")["_content"])))
            try:
                schema.validate(invalid)
            except ValidationError as exc:
                raise APIError("invalid action", diagnostic={"failure_kind": "response_schema",
                                 "stage": "response_schema_validate"}) from exc
            self.fail("The deadline schema accepted an evidence action")

        result, trace, measure = self.run_ground(chat, EVIGROUND_MAX_DECISION_ROUNDS="1")
        self.assertIsNone(result["predicted_id"])
        measure.assert_not_called()
        self.assertEqual(trace["blocked_requests"][0]["reason"], "action_not_allowed")
        self.assertEqual(trace["termination_cause"], "budget_exhausted")

    def test_short_replies_request_a_revision_reason_without_relaxing_the_schema(self):
        def chat(messages, **kwargs):
            self.assertIn('Use "Initial plan"', messages[0]["content"])
            self.assertIn('"No DAG change"', messages[0]["content"])
            action = json.loads(reply(QUERY, "abstain", "initial")["_content"])
            schema = Draft202012Validator(kwargs["response_schema"]["schema"])
            self.assertTrue(schema.is_valid(action))
            action["monitor"]["revision_reason"] = ""
            self.assertFalse(schema.is_valid(action))
            return reply(QUERY, "abstain", "initial")

        self.run_ground(chat, EVIGROUND_MAX_DECISION_ROUNDS="1",
                        EVIGROUND_EXPLICIT_DAG_REVISION_REASON="1")

    def test_verify_stagnation_finalizes_despite_successful_inspections(self):
        for candidate_count, first_mode, rounds_to_finish in ((2, "VERIFY", 3), (3, "EXPLORE", 4)):
            with self.subTest(first_mode=first_mode):
                actions = ("inspect",) * rounds_to_finish + ("abstain",)
                sent = []

                def chat(messages, **kwargs):
                    step = len(sent)
                    state = json.loads(messages[-1]["content"][0]["text"])
                    sent.append(state["state_policy"])
                    action = json.loads(reply(QUERY, actions[step], "initial")["_content"])
                    if actions[step] == "inspect":
                        action["azimuth_deg"] = 30 * step
                    schema = Draft202012Validator(kwargs["response_schema"]["schema"])
                    self.assertTrue(schema.is_valid(action))
                    if actions[step] == "abstain":
                        self.assertTrue(all(branch["properties"]["action"]["enum"] == ["finish"]
                                            for branch in schema.schema["anyOf"]))
                    return response(action)

                result, trace, _ = self.run_ground(chat, candidate_count=candidate_count,
                                                   EVIGROUND_MAX_DECISION_ROUNDS="6",
                                                   EVIGROUND_STATE_VERIFY_STAGNATION_ROUNDS="3")
                self.assertIsNone(result["predicted_id"])
                self.assertEqual(sent[0]["mode"], first_mode)
                self.assertEqual(sent[-1], {"mode": "FINALIZE", "trigger": "verification_stagnation"})
                self.assertEqual(len(sent), rounds_to_finish + 1)
                self.assertEqual(trace["react_budget"]["successful_tool_calls"], rounds_to_finish)

    def test_accepted_dag_progress_restarts_verify_stagnation_count(self):
        sent = []

        def chat(messages, **kwargs):
            step = len(sent)
            state = json.loads(messages[-1]["content"][0]["text"])
            sent.append(state["state_policy"]["mode"])
            action = json.loads(reply(QUERY, "inspect" if step < 3 else "abstain", "initial")["_content"])
            check, verify = action["monitor"]["nodes"]
            next_check = {**check, "id": "next", "goal": "recheck the chair", "depends_on": ["check"]}
            verify["depends_on"] = ["next"]
            action["monitor"]["nodes"].insert(1, next_check)
            if step:
                check.update(status="completed", evidence_ids=["observation_1"], conclusion="chair compared")
                if step < 3:
                    action["monitor"]["current_node_id"] = "next"
            if step < 3:
                action["azimuth_deg"] = 30 * step
            return response(action)

        result, trace, _ = self.run_ground(chat, EVIGROUND_MAX_DECISION_ROUNDS="5",
                                           EVIGROUND_STATE_VERIFY_STAGNATION_ROUNDS="2")
        self.assertIsNone(result["predicted_id"])
        self.assertEqual(sent, ["VERIFY"] * 4)
        self.assertEqual([step["verification_stagnant"] for step in trace["state_policy_history"]], [0, 1, 0, 1])

    def test_verify_stagnation_does_not_change_legacy_modes(self):
        steps = ("inspect", "schema_error", "finish")
        for mode in ("off", "linear"):
            with self.subTest(mode=mode):
                default = capture(QUERY, steps, EVIGROUND_POLICY_MODE=mode)
                configured = capture(QUERY, steps, EVIGROUND_POLICY_MODE=mode,
                                     EVIGROUND_STATE_VERIFY_STAGNATION_ROUNDS="1")
                self.assertEqual(configured, default)


if __name__ == "__main__":
    unittest.main()
