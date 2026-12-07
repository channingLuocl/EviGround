import json
import os
from unittest import TestCase
from unittest.mock import patch

from eviground.api.client import request_options
from eviground.grounding import candidate_backoff


class CandidateBackoffTests(TestCase):
    def test_visual_additions_keep_proposal_identity_and_validate_the_shortlist(self):
        objects = [
            {"bbox_id": i, "bbox_3d": [i, 0, 0, 1, 1, 1], "target": "cabinet"}
            for i in range(9)
        ]
        retained = objects[:1]
        views = [{"image": "cutaway.png"}, {"image": "top.png"}]
        calls = []
        with patch.object(candidate_backoff, "image_part", side_effect=lambda view: {"image": view}), \
             patch.object(candidate_backoff, "chat") as chat:
            chat.return_value = {"_content": '{"ids":[5,2]}', "_finish_reason": "stop"}
            additions = candidate_backoff.visual_candidate_additions(
                "A dryer behind the washing machine.", ["dryer"], objects, retained, views, calls
            )
            self.assertEqual(additions, [objects[5], objects[2]])
            self.assertEqual(retained, objects[:1])
            self.assertEqual(calls[0]["stage"], "candidate_retrieval")
            content = chat.call_args.args[0][-1]["content"]
            payload = json.loads(content[0]["text"])
            with patch.dict(os.environ, {"EVIGROUND_ENABLE_THINKING": "1",
                                         "EVIGROUND_OPENAI_TOKEN_PARAMETER": "max_completion_tokens"}):
                options = request_options(**chat.call_args.kwargs)
            self.assertFalse(options["enable_thinking"])
            self.assertEqual(options["max_completion_tokens"], 160)
            self.assertEqual([view["image"] for view in content[1:]], ["cutaway.png", "top.png"])
            self.assertEqual(payload["already_retained_ids"], [0])
            self.assertEqual(payload["max_additional_ids"], 6)
            self.assertEqual(set(payload["scene_instances"][0]), {"id", "labels", "box"})
            for invalid in ([0], [99], [True], [5, 5], list(range(1, 8))):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    chat.return_value["_content"] = json.dumps({"ids": invalid})
                    candidate_backoff.visual_candidate_additions(
                        "A dryer", ["dryer"], objects, retained, views, []
                    )
