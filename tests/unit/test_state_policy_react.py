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
from tests.unit.test_e2_prompt_fingerprint import PAPER, reply


QUERY = "the chair closer to the table"


class StatePolicyReActTests(unittest.TestCase):
    def run_ground(self, chat, **env):
        objects = [
            {"bbox_id": oid, "target": category, "bbox_3d": [oid, 0, .5, 1, 1, 1],
             "category_hypotheses": [{"category": category, "rank": 1, "gap_from_top1": 0}]}
            for oid, category in ((1, "chair"), (2, "chair"), (3, "table"), (4, "lamp"))
        ]
        views = [{"image": "initial.png", "kind": "overview"}]
        trace = {"steps": [], "internal_usage": {"render": 0, "compute": 0, "visual_check": 0}}
        with (TemporaryDirectory() as out,
              patch.dict(os.environ, PAPER | {"EVIGROUND_POLICY_MODE": "state"} | env, clear=True),
              patch("eviground.rendering.overview.scene_views", return_value=views),
              patch.object(react, "image_part", side_effect=lambda p: {"image": p}),
              patch.object(react, "chat", side_effect=chat),
              patch.object(react, "measure", wraps=react.measure) as measure):
            result = react.ground(QUERY, parsed(anchors=("table",)), objects, objects[:2],
                                  np.zeros((4, 3)), np.zeros((4, 3)), np.arange(4), Path(out), [], trace, 2)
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


if __name__ == "__main__":
    unittest.main()
