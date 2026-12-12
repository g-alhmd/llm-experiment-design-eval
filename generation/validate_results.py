"""Validate individual result records independently of provider APIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prompts import validate_design


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="results/raw")
    args = parser.parse_args()
    failures = 0
    files = sorted(Path(args.path).glob("P*/**/run_*.json"))
    for path in files:
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
            if record.get("status") != "success":
                errors = [f"record status is {record.get('status')}"]
            else:
                errors = validate_design(record.get("parsed_response"), record["paper_id"])
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            errors = [str(exc)]
        if errors:
            failures += 1
            print(f"FAIL {path}: {'; '.join(errors)}")
        else:
            print(f"OK   {path}")
    print(f"Checked {len(files)} file(s); {failures} failed validation")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

