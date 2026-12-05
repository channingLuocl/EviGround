"""Run the local ScanRefer state-policy replay and update the full archive."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    desktop = Path.home() / "Desktop"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=desktop / "论文/数据记录/results_scanrefer.json")
    parser.add_argument("--data-root", type=Path, default=Path("/Volumes/KESU/datasets/ScanRefer"))
    parser.add_argument("--output", type=Path, default=desktop / "scanrefer-st-replay")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    data = args.data_root
    repo = Path(__file__).resolve().parents[1]
    config = Path.home() / ".config/eviground"
    qwen = json.loads((config / "scanrefer-qwen38-vision.json").read_text())
    channels = json.loads((config / "scanrefer-three-providers.json").read_text())["channels"]
    glm = next((c for c in channels if c["model"] == "glm-5.3"
                and c["base_url"] == "https://open.bigmodel.cn/api/paas/v4"), None)
    if (qwen["model"] != "qwen3.8-flash" or not qwen["key"].strip()
            or glm is None or not glm["key"].strip()):
        parser.error("Expected the existing Qwen3.8-flash and Zhipu GLM-5.3 API configurations")

    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIGROUND_", "SEEGROUND_"))}
    env.update(
        PYTHONPATH=str(repo / "src"), PYTHON_DOTENV_DISABLED="1",
        EVIGROUND_API_KEY=qwen["key"], EVIGROUND_MODEL=qwen["model"],
        EVIGROUND_BASE_URL=qwen["base_url"], EVIGROUND_ZHIPU_TEXT_API_KEY=glm["key"],
        EVIGROUND_API_READ_TIMEOUT="300", EVIGROUND_ENABLE_THINKING="1",
        EVIGROUND_OPENAI_TEMPERATURE="0",
        EVIGROUND_POLICY_MODE="state", EVIGROUND_DAG_MONITOR_ENABLED="1",
        EVIGROUND_PAPER_ABLATION="1", EVIGROUND_MAX_DECISION_ROUNDS="19",
        EVIGROUND_DAG_REPAIR_LIMIT="19", EVIGROUND_STATE_VERIFY_STAGNATION_ROUNDS="3",
        EVIGROUND_TERMINAL_VISUAL_SELECTION="1",
    )
    command = [
        sys.executable, "-B", "-u", "-m", "eviground.cli.ground",
        "--manifest", str(data / "scanrefer_val_manifest.json"),
        "--predictions", str(data / "scanrefer_mask3d_r8_verified_export"),
        "--scene-root", str(data / "scanrefer_mask3d_prepared_scenes"),
        "--proposal-policy", str(data / "proposal_policies/mask_nms080_with_scores_v1.json"),
        "--scanrefer-replay-archive", str(args.archive),
        "--output", str(args.output), "--category-top-k", "5",
        "--review-limit", "19", "--workers", "4", "--api-concurrency", "4",
    ]
    if args.prepare_only:
        command.append("--prepare-only")
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
