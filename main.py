"""Run the demo or verify a UTF-8 answer file against one source."""

import argparse
import json
import sys
from pathlib import Path

from checker import check_answer, check_context


EXAMPLES = Path(__file__).parent / "examples"


def read(path):
    return path.read_text(encoding="utf-8-sig")


def print_report(report):
    for result in report["claims"]:
        print(f"[{result['verdict'].upper()}] {result['claim']}")
        print(f"  {result['reason']}")
        for source in result["evidence"]:
            print(f"  [{source['id']}] {source['text']}")
    score = report["faithfulness"]
    print(f"Faithfulness: {score:.0%}" if score is not None else "No claims to check.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--reference", type=Path, help="full policy text file")
    inputs.add_argument("--chunks", type=Path, help="JSON array of {id, text} objects")
    parser.add_argument("--answer", type=Path, help="generated answer text file")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args()
    if bool(args.answer) != bool(args.reference or args.chunks):
        parser.error("Provide --answer with either --reference or --chunks.")

    try:
        answer = read(args.answer or EXAMPLES / "mixed.txt")
        reports = {}
        if not args.chunks:
            reports["document"] = check_answer(read(args.reference or EXAMPLES / "policy.txt"), answer)
        if not args.reference:
            chunks = json.loads(read(args.chunks or EXAMPLES / "chunks.json"))
            reports["chunks"] = check_context(chunks, answer)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for mode, report in reports.items():
            print(f"\n--- {mode.upper()} ---")
            print_report(report)


if __name__ == "__main__":
    # Redirected output on Windows can default to a legacy code page.
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
