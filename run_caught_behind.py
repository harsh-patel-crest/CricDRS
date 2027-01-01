"""Run one silent caught-behind review with a bat close-up and keeper view."""
import argparse
import json
from pathlib import Path
import tempfile

from drs_core.caught_behind import review
from drs_core.ball_input import add_ball_args, resolve_ball_model
from drs_core.inference import add_device_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).parent/"downloads")
    parser.add_argument("--output", type=Path, default=Path("output"),
                        help="Parent directory for a fresh caught-* review")
    parser.add_argument("--check", action="store_true", help="Write the JSON report only")
    add_device_argument(parser)
    add_ball_args(parser)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Missing video {args.video}")
    try:
        weights, mode = resolve_ball_model(args.ball_model, args.ball_input, args.model_dir)
    except ValueError as exc:
        parser.error(str(exc))
    for path in (args.model_dir/"yolov8n-pose.pt", weights):
        if not path.is_file():
            parser.error(f"Missing local model {path}")
    result = review(args.video, args.model_dir, args.device, ball_model=weights, ball_input=mode)
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="caught-", dir=args.output))
    print(folder.resolve(), flush=True)
    (folder/"review.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["decision"], *result["reasons"], sep="\n")
    if result["status"] == "unavailable":
        return 2
    change = result["visual_edge"]["deflection"]
    print("Visual deflection", change["status"], change["reason"])
    if not args.check:
        from drs_core.caught_replay import render
        render(args.video, result, folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
