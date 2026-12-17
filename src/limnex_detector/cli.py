"""
limnex_detector/cli.py

The `limnex-detector` command:

    limnex-detector download [--force] [--revision REV]
    limnex-detector check <url> [--explain] [--json]
    limnex-detector serve [--host HOST] [--port PORT]

`check` never opens the link: it reads the text of the link only.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional, Sequence

from limnex_detector import __version__
from limnex_detector.ensemble.ensemble_scorer import EnsembleScorerError
from limnex_detector.model_files import (
    HF_REPO_ID,
    MODEL_VERSION,
    ModelFilesError,
    cache_dir,
    download,
)

#: Exit codes.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_SCORED = 2

#: Display names of the four members, by their key in the ensemble.
MEMBER_NAMES = {
    "rf": "Random forest",
    "cb": "CatBoost",
    "cnn": "Character CNN",
    "t": "Character Transformer",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="limnex-detector",
        description=f"Limnex Detector {MODEL_VERSION}: checks whether a web link looks like phishing, "
                    "from the link alone (the page is never opened).",
    )
    parser.add_argument("--version", action="version",
                        version=f"limnex-detector {__version__} (model {MODEL_VERSION})")
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser("download", help="download the model files and verify each SHA-256")
    p_download.add_argument("--force", action="store_true", help="download again even if the files are present")
    p_download.add_argument("--revision", default=None, help="a revision of the model repo (default: main)")

    p_check = sub.add_parser("check", help="check one link")
    p_check.add_argument("url", help="the link to check (it is not opened)")
    p_check.add_argument("--explain", action="store_true", help="also show the reasons and each model's share")
    p_check.add_argument("--json", action="store_true", help="print the full result as JSON")

    p_serve = sub.add_parser("serve", help="run the HTTP API (the /v1 routes)")
    p_serve.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    return parser


# --------------------------------------------------------------------------- #
# Commands                                                                    #
# --------------------------------------------------------------------------- #

def cmd_download(args: argparse.Namespace) -> int:
    print(f"Model {MODEL_VERSION} from {HF_REPO_ID} into {cache_dir()}")
    download(MODEL_VERSION, force=args.force, revision=args.revision)
    print("All model files are present and verified.")
    return EXIT_OK


def cmd_check(args: argparse.Namespace) -> int:
    from limnex_detector.serving import PhishingScorer

    scorer = PhishingScorer.load(version=MODEL_VERSION, with_explanation=args.explain)
    result = scorer.score(args.url, include_explanation=args.explain)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    else:
        print("\n".join(format_result(result.as_dict(), explain=args.explain)))
    return EXIT_OK if result.status.value == "scored" else EXIT_NOT_SCORED


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from limnex_detector.api.main import create_app

    # One worker on purpose: the model is loaded once per process.
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1)
    return EXIT_OK


# --------------------------------------------------------------------------- #
# Plain-text output                                                           #
# --------------------------------------------------------------------------- #

def format_result(data: dict, explain: bool = False) -> List[str]:
    """Human-readable lines for one result (ScoreResult.as_dict())."""
    from limnex_detector.serving import LEVEL_VERDICTS, Level

    lines = [f"Link:         {data.get('url_input') or data.get('url_normalized')}"]
    if data["status"] != "scored":
        lines.append(f"Verdict:      not checked ({data['status']})")
        if data.get("detail"):
            lines.append(f"Why:          {data['detail']}")
        return lines

    level = data.get("level")
    if level is not None:
        lines.append(f"Verdict:      {LEVEL_VERDICTS[Level(level)]}")
        lines.append(f"Risk level:   {level}")
    else:
        lines.append(f"Verdict:      {'phishing' if data.get('decision') else 'no warning signs found'}")
    probability = data.get("probability")
    if probability is None:
        lines.append(f"Probability:  not computed (decided by the {data.get('decision_source')} policy)")
    else:
        lines.append(f"Probability:  {probability:.4f}")
    if data.get("scheme_assumed"):
        lines.append("Note:         no protocol was given, so https:// was assumed")

    if explain:
        reasons = data.get("reasons") or []
        lines.append("Reasons:" if reasons else "Reasons:      none available")
        for reason in reasons:
            arrow = {"toward_phishing": "+", "toward_legitimate": "-"}.get(reason.get("direction"), " ")
            lines.append(f"  {arrow} {reason.get('title')}: {reason.get('detail')}")
        contributions = data.get("member_contributions") or []
        if contributions:
            lines.append("Each model's share (signed push on the final score):")
            for c in contributions:
                name = MEMBER_NAMES.get(c.get("member"), c.get("member"))
                lines.append(f"  {name:<22} {c.get('contribution', 0.0):+.3f}")
    return lines


# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    # The scorer logs one JSON record per request at INFO; keep the CLI quiet.
    for name in ("serving.scorer", "explanation.engine"):
        logging.getLogger(name).setLevel(logging.ERROR)
    handlers = {"download": cmd_download, "check": cmd_check, "serve": cmd_serve}
    try:
        return handlers[args.command](args)
    except ModelFilesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except EnsembleScorerError as exc:
        print(f"error: {exc}\nRun `limnex-detector download --force` to fetch the model files again.",
              file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
