"""Checks decisions and action items written by someone else (an AI agent, a person) against the
transcript, with the same rule the built-in extractor uses: an item stays only if its quote is in
the transcript (case and punctuation ignored, 90% or more similar).

    python -m minutes.check meeting.minutes.json items.json

items.json is a list of {"type": "decision" | "action", "text": "...", "quote": "..."}.
Prints {"kept": [...], "dropped": [...]} as JSON. A kept item gains the speaker and the start and
end time of the line its quote comes from.

Unlike the extractor, a quote may also run over two or three consecutive lines: speaker turns cut
sentences ("are we happy with the cost in" / "that? Yeah, that was feasible."), and someone quoting
the transcript will copy across the cut. Such an item names every speaker of those lines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from minutes.quotes import check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("minutes", type=Path, help="the .minutes.json written by minutes.process")
    ap.add_argument("items", type=Path, help="a JSON list of {type, text, quote}")
    args = ap.parse_args()
    lines = json.loads(args.minutes.read_text(encoding="utf-8"))["lines"]
    items = json.loads(args.items.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        sys.exit("items.json must be a JSON list of {type, text, quote}")
    print(json.dumps(check(items, lines), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
