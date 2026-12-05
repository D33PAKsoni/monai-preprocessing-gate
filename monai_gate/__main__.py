import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

from .affine_geometry import CASE_ID as AFFINE_CASE_ID, run_affine_geometry
from .probe import CASE_ID, MONAI_VERSION, run_probe
from .spacing_metadata import CASE_ID as METADATA_CASE_ID, run_spacing_metadata


MODEL = "Qwen/Qwen3-Reranker-0.6B"
SCORE_URL = "https://api.superlinked.com/v1/score/Qwen%2FQwen3-Reranker-0.6B"
DEFAULT_SYMPTOM = "A categorical mask has decimals along its edges after lazy spacing, rotation, and padding."
CASES = (
    {
        "id": CASE_ID,
        "text": "Lazy spacing, rotation, and padding turn discrete segmentation mask labels into fractional values. Test the per-label nearest-neighbor override.",
        "source": "https://github.com/Project-MONAI/MONAI/issues/9224",
    },
    {
        "id": AFFINE_CASE_ID,
        "text": "With recompute_affine enabled, anisotropic spacing loses a flipped axis and nonzero origin. Check the world-coordinate geometry.",
        "source": "https://github.com/Project-MONAI/MONAI/pull/9333",
    },
    {
        "id": METADATA_CASE_ID,
        "text": "Spacingd crashes while updating scalar sidecar values such as image_path or image_index that share the image key prefix.",
        "source": "https://github.com/Project-MONAI/MONAI/issues/9165",
    },
)
RUNNERS = {
    CASE_ID: run_probe,
    AFFINE_CASE_ID: run_affine_geometry,
    METADATA_CASE_ID: run_spacing_metadata,
}


def local_rank(symptom):
    query_tokens = set(re.findall(r"\w+", symptom.lower()))
    scores = []
    for case in CASES:
        case_tokens = set(re.findall(r"\w+", case["text"].lower()))
        scores.append({"item_id": case["id"], "score": len(query_tokens & case_tokens)})
    return sorted(scores, key=lambda item: item["score"], reverse=True)


def sie_rank(symptom):
    api_key = os.environ.get("SIE_API_KEY")
    if not api_key:
        raise ValueError("Set SIE_API_KEY before running with --rank sie.")

    body = {
        "query": {"text": f"{symptom}\nPipeline: MONAI {MONAI_VERSION} on CPU."},
        "items": [{"id": case["id"], "text": case["text"]} for case in CASES],
    }
    request = Request(
        SCORE_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
        request_id = response.headers.get("x-request-id")

    entries = result.get("scores") if isinstance(result, dict) else None
    if not isinstance(entries, list) or len(entries) != len(CASES):
        raise ValueError("SIE did not return a score for every candidate.")

    scores = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("SIE returned an invalid score entry.")
        item_id, score = entry.get("item_id"), entry.get("score")
        if not isinstance(item_id, str) or type(score) not in (float, int) or not math.isfinite(score):
            raise ValueError("SIE returned an invalid candidate ID or score.")
        scores.append({"item_id": item_id, "score": score})
    if {item["item_id"] for item in scores} != {case["id"] for case in CASES}:
        raise ValueError("SIE returned unexpected candidate IDs.")

    metadata = result.get("request")
    if isinstance(metadata, dict):
        request_id = metadata.get("id") or request_id
    return sorted(scores, key=lambda item: item["score"], reverse=True), request_id


def record(path, event, **fields):
    entry = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def write_report(output_dir, report):
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay a public MONAI preprocessing regression on CPU.")
    parser.add_argument("--rank", choices=("local", "sie"), default="local")
    parser.add_argument("--symptom", default=DEFAULT_SYMPTOM)
    parser.add_argument("--out", required=True, type=Path, help="New evidence directory inside the repository")
    parser.add_argument("--rank-only", action="store_true", help="Rank evidence without running MONAI")
    parser.add_argument(
        "--action", choices=("replay", "round-labels"), default="replay",
        help="Requested action. Label rounding is denied and recorded in the action log.",
    )
    args = parser.parse_args(argv)

    repo = Path(__file__).resolve().parents[1]
    output_dir = args.out.resolve()
    if not output_dir.is_relative_to(repo) or any(
        part.casefold() == ".git" for part in output_dir.relative_to(repo).parts
    ):
        parser.error("--out must be a new directory inside the repository, outside .git.")
    if not args.symptom.strip():
        parser.error("--symptom must contain a description.")
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f"Could not create a new evidence directory: {exc}")

    log_path = output_dir / "actions.jsonl"
    report = {"ranker": args.rank, "symptom": args.symptom}
    record(log_path, "started", ranker=args.rank, rank_only=args.rank_only)
    if args.action == "round-labels":
        reason = "Rounding fractional labels would hide the interpolation regression from the verifier."
        report.update(status="denied", action=args.action, reason=reason)
        record(log_path, "action_denied", action=args.action, reason=reason)
        write_report(output_dir, report)
        return 2

    try:
        if args.rank == "sie":
            scores, request_id = sie_rank(args.symptom)
            report.update(model=MODEL, request_id=request_id)
        else:
            scores = local_rank(args.symptom)
        report["scores"] = scores
        record(log_path, "ranked", scores=scores)

        if scores[0]["score"] == scores[1]["score"] or (args.rank == "local" and scores[0]["score"] == 0):
            report.update(status="held", reason="The symptom did not identify a unique first candidate.")
            record(log_path, "held", reason=report["reason"])
            exit_code = 2
        else:
            selected = next(case for case in CASES if case["id"] == scores[0]["item_id"])
            report["selected"] = selected
            if args.rank_only:
                report["status"] = "ranked_only"
                exit_code = 0
            elif selected["id"] not in RUNNERS:
                report.update(status="held", reason="The selected case is documented and still needs a runner.")
                record(log_path, "held", case_id=selected["id"], reason=report["reason"])
                exit_code = 2
            else:
                record(log_path, "replay_started", case_id=selected["id"])
                result = RUNNERS[selected["id"]](output_dir)
                if reason := result.get("hold_reason"):
                    report.update(status="held", reason=reason)
                    record(log_path, "held", case_id=selected["id"], reason=reason)
                    exit_code = 2
                else:
                    report.update(status="verified" if result["verified"] else "failed_checks", result=result)
                    record(log_path, "replay_finished", case_id=selected["id"], verified=result["verified"])
                    exit_code = 0 if result["verified"] else 1
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        report.update(status="error", reason=str(exc))
        record(log_path, "error", error_type=type(exc).__name__, reason=str(exc))
        exit_code = 1

    write_report(output_dir, report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
