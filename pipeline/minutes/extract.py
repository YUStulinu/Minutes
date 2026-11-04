"""Decisions and action items from a transcript, each tied to the exact words it comes from.

A local language model (Qwen2.5-7B-Instruct in llama-server) reads the transcript in overlapping
parts and lists decisions and action items, each with a quote copied from the transcript. Then:

  1. Each quote is looked up in the transcript (case and punctuation ignored, a near match of 90%
     or more accepted, since the model sometimes drops a filler word). An item whose quote is not
     there is dropped: it may be invented.
  2. A found quote gives the item its speaker and its time in the meeting, so the app can play it.
  3. Items repeated across overlapping parts are merged.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import httpx
from rapidfuzz import fuzz

PROMPT = """Here is part of a meeting transcript. Each line is "[time] speaker: words".

{transcript}

List what this part of the meeting settled:
- "decision": something the group agreed or chose;
- "action": something a person or the group will do after this point.
Only include what is said here, not general discussion. For each item give:
- "type": "decision" or "action";
- "text": one plain sentence stating it (for actions: who will do what);
- "quote": the exact words from the transcript that show it, copied character for character
  (5 to 40 words, from one line).
Return {{"items": []}} if nothing was settled."""

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"type": {"type": "string", "enum": ["decision", "action"]},
                                     "text": {"type": "string"}, "quote": {"type": "string"}},
    "required": ["type", "text", "quote"]}}}, "required": ["items"]}


@dataclass
class Item:
    type: str
    text: str
    quote: str
    speaker: str
    start: float
    end: float


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", s.lower()).split())


def chunks(lines: list[dict], words: int = 1500, overlap: int = 200) -> list[list[dict]]:
    """Parts of about `words` words, each starting `overlap` words before the previous one ended."""
    out, i = [], 0
    while i < len(lines):
        n, j = 0, i
        while j < len(lines) and n < words:
            n += len(lines[j]["text"].split())
            j += 1
        out.append(lines[i:j])
        if j >= len(lines):
            break
        back, k = 0, j
        while k > i + 1 and back < overlap:
            k -= 1
            back += len(lines[k]["text"].split())
        i = k
    return out


def render(lines: list[dict]) -> str:
    return "\n".join(f"[{int(l['start'] // 60):02d}:{int(l['start'] % 60):02d}] {l['speaker']}: {l['text']}" for l in lines)


def anchor(quote: str, lines: list[dict]) -> dict | None:
    """The transcript line holding the quote (90%+ similar), or None."""
    q = norm(quote)
    if len(q.split()) < 3:
        return None
    best, score = None, 0.0
    for line in lines:
        s = fuzz.partial_ratio(q, norm(line["text"])) if len(norm(line["text"])) >= len(q) * 0.8 else 0.0
        if s > score:
            best, score = line, s
    return best if score >= 90 else None


def ask(client: httpx.Client, url: str, part: list[dict]) -> list[dict]:
    body = {"messages": [{"role": "user", "content": PROMPT.format(transcript=render(part))}],
            "temperature": 0, "max_tokens": 1200,
            "response_format": {"type": "json_schema", "json_schema": {"name": "minutes", "schema": SCHEMA}}}
    try:
        r = client.post(f"{url}/v1/chat/completions", json=body)
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"]).get("items", [])
    except (httpx.HTTPError, KeyError, ValueError):
        return []


def extract(lines: list[dict], url: str = "http://127.0.0.1:8095") -> tuple[list[Item], dict]:
    parts = chunks(lines)
    client = httpx.Client(timeout=600)
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda p: ask(client, url, p), parts))
    items: list[Item] = []
    proposed = unanchored = 0
    for part, found in zip(parts, answers):
        for it in found:
            proposed += 1
            line = anchor(it.get("quote", ""), part)
            if line is None:
                unanchored += 1
                continue
            new = Item(it["type"], " ".join(it["text"].split()), " ".join(it["quote"].split()), line["speaker"],
                       line["start"], line["end"])
            if not any(o.type == new.type and fuzz.token_set_ratio(o.text, new.text) >= 85 for o in items):
                items.append(new)
    items.sort(key=lambda i: i.start)
    return items, {"parts": len(parts), "proposed": proposed, "dropped_unanchored": unanchored, "kept": len(items)}


def to_json(items: list[Item]) -> list[dict]:
    return [asdict(i) for i in items]
