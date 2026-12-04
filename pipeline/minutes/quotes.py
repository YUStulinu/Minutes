"""Is a quote really in the transcript? The one rule every item has to pass: case and punctuation
ignored, the quote is 90% or more similar to part of one line (or of two or three lines in a row).

Standard library only, so the light install (minutes.lite) can use it without the Python
environment. With rapidfuzz installed, its partial_ratio does the scoring; otherwise a pure-Python
one does (the same algorithm as fuzzywuzzy's, slower but fine for a meeting).
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

try:
    from rapidfuzz.fuzz import partial_ratio
except ImportError:  # the light install
    def partial_ratio(a: str, b: str) -> float:
        """How well the shorter string matches its best-aligned part of the longer one (0-100)."""
        short, long = (a, b) if len(a) <= len(b) else (b, a)
        if not short:
            return 0.0
        best = 0.0
        for i, j, _ in SequenceMatcher(None, short, long, autojunk=False).get_matching_blocks():
            start = max(j - i, 0)
            r = SequenceMatcher(None, short, long[start:start + len(short)], autojunk=False).ratio()
            if r > 0.995:
                return 100.0
            best = max(best, r)
        return best * 100


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", s.lower()).split())


NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "cannot", "without"}
NUMBER_WORDS = set(("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred "
                    "thousand million billion half double twice").split())


def critical(w: str) -> bool:
    """Words that change what a sentence says when added, left out or changed: numbers and negations."""
    return any(c.isdigit() for c in w) or w in NEGATIONS or w in NUMBER_WORDS or w.endswith("n't")


def same_facts(q: str, t: str) -> bool:
    """The numbers and negations of the quote are exactly those of the stretch of the line it matches."""
    qw, tw = q.split(), t.split()
    blocks = [b for b in SequenceMatcher(None, qw, tw, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return False
    stretch = tw[blocks[0].b:blocks[-1].b + blocks[-1].size]
    return sorted(filter(critical, qw)) == sorted(filter(critical, stretch))


def anchor(quote: str, lines: list[dict]) -> dict | None:
    """The transcript line holding the quote (90%+ similar, same numbers and negations), or None."""
    q = norm(quote)
    if len(q.split()) < 3:
        return None
    scored = []
    for line in lines:
        t = norm(line["text"])
        s = partial_ratio(q, t) if len(t) >= len(q) * 0.8 else 0.0
        if s >= 90:
            scored.append((s, line, t))
    scored.sort(key=lambda x: -x[0])  # stable: equal scores keep transcript order
    return next((line for _, line, t in scored if same_facts(q, t)), None)


def joined(lines: list[dict], width: int) -> list[dict]:
    """Every run of `width` consecutive lines as one line."""
    out = []
    for i in range(len(lines) - width + 1):
        run = lines[i:i + width]
        speakers = list(dict.fromkeys(l["speaker"] for l in run))
        out.append({"speaker": ", ".join(speakers), "start": run[0]["start"], "end": run[-1]["end"],
                    "text": " ".join(l["text"] for l in run)})
    return out


def find(quote: str, lines: list[dict]) -> dict | None:
    for width in (1, 2, 3):
        line = anchor(quote, lines if width == 1 else joined(lines, width))
        if line is not None:
            return line
    return None


def check(items: list[dict], lines: list[dict]) -> dict:
    kept, dropped = [], []
    for it in items:
        line = find(str(it.get("quote", "")), lines)
        if line is None:
            dropped.append(it)
        else:
            kept.append({**it, "speaker": line["speaker"], "start": line["start"], "end": line["end"]})
    kept.sort(key=lambda i: i["start"])
    return {"kept": kept, "dropped": dropped}
