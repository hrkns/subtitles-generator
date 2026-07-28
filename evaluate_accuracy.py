"""Command-line entry point for deterministic SRT accuracy evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

MODULES_DIRECTORY = Path(__file__).resolve().parent / "modules"
if str(MODULES_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(MODULES_DIRECTORY))

from srt_evaluation import (  # noqa: E402 - local module path is set above
    EvaluationError,
    evaluate_manifest,
    report_as_json,
    report_as_text,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare generated and reference SRT files from a versioned JSON "
            "manifest without reading or retaining source media."
        )
    )
    parser.add_argument("manifest", help="Path to an evaluation manifest JSON file.")
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Report format written to stdout or --output (default: text).",
    )
    parser.add_argument("--output", help="Optional report output file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        report = evaluate_manifest(args.manifest)
        rendered = report_as_json(report) if args.format == "json" else report_as_text(report)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(rendered)
    except (EvaluationError, OSError) as error:
        print(f"accuracy evaluation failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
