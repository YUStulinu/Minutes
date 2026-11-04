"""How many of the decisions and actions in AMI's summaries the extractor finds.

AMI's annotators wrote, for each scenario meeting, an abstractive summary with an "actions" and
a "decisions" section. For each test meeting the extractor runs twice:

  pipeline    on Minutes' own transcript and speakers (Whisper, then the ECAPA clustering);
  reference   on AMI's manual transcript with the true speakers, to separate extraction errors
              from transcription errors.

Matching an extracted item to a summary sentence is a judgement of meaning, so the same local
model judges it, shown one summary sentence and all the numbered extracted items (decisions and
actions alike: the summaries and the extractor often file the same point differently). Its
verdicts were spot-checked by hand (see the README). Precision against the summaries understates
the extractor: the summaries keep only the main points, while a meeting settles many small ones.

    python -m minutes.evaluate_actions   writes results/actions.json and data/extracted/
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import httpx

from minutes.ami import MEETINGS, ROOT
from minutes.extract import extract, to_json

JUDGE = """A meeting summary says the group {kind}:
"{gold}"

Items extracted automatically from the meeting transcript:
{items}

Which items state the same {noun} as the summary sentence (the same thing decided or to be done;
wording and detail may differ)? Answer in JSON with the list of matching item numbers, empty if none."""
SCHEMA = {"type": "object", "properties": {"matches": {"type": "array", "items": {"type": "integer"}}}, "required": ["matches"]}
URL = "http://127.0.0.1:8095"


def judge(client: httpx.Client, gold: str, kind: str, items: list[dict]) -> list[int]:
    if not items:
        return []
    listing = "\n".join(f"{i + 1}. {it['text']}" for i, it in enumerate(items))
    prompt = JUDGE.format(kind="decided" if kind == "decision" else "will do this", gold=gold, items=listing,
                          noun="decision" if kind == "decision" else "action")
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 100,
            "response_format": {"type": "json_schema", "json_schema": {"name": "match", "schema": SCHEMA}}}
    r = client.post(f"{URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    picked = json.loads(r.json()["choices"][0]["message"]["content"])["matches"]
    return sorted({i - 1 for i in picked if 1 <= i <= len(items)})


def reference_lines(meeting: str) -> list[dict]:
    """AMI's manual words grouped into speaker lines."""
    lines: list[dict] = []
    for w in json.loads((MEETINGS / f"{meeting}.words.json").read_text()):
        if lines and lines[-1]["speaker"] == w["speaker"] and w["start"] - lines[-1]["end"] < 2.0:
            lines[-1]["text"] += " " + w["w"]
            lines[-1]["end"] = w["end"]
        else:
            lines.append({"speaker": w["speaker"], "start": w["start"], "end": w["end"], "text": w["w"]})
    return lines


def main() -> None:
    index = json.loads((MEETINGS / "index.json").read_text())
    meetings = sorted(m for m, v in index.items() if v["split"] == "test" and v["actions"] is not None)
    client = httpx.Client(timeout=600)
    out_dir = ROOT / "data" / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for source in ("pipeline", "reference"):
        found_gold = {"action": 0, "decision": 0}
        total_gold = {"action": 0, "decision": 0}
        matched_items = total_items = proposed = dropped = 0
        per_meeting = {}
        for m in meetings:
            if source == "pipeline":
                lines = json.loads((ROOT / "data" / "minutes" / f"{m}.minutes.json").read_text())["lines"]
            else:
                lines = reference_lines(m)
            items, info = extract(lines, URL)
            items = to_json(items)
            proposed += info["proposed"]
            dropped += info["dropped_unanchored"]
            summary = json.loads((MEETINGS / f"{m}.summary.json").read_text())
            matched = set()
            hits = {}
            for kind, key in (("action", "actions"), ("decision", "decisions")):
                # Every extracted item is a candidate: where a summary puts a point (decision or
                # action) and where the extractor puts it often differ for the same thing.
                pool = list(range(len(items)))
                with ThreadPoolExecutor(4) as ex:
                    verdicts = list(ex.map(lambda g: judge(client, g, kind, [items[i] for i in pool]), summary[key]))
                for gold, v in zip(summary[key], verdicts):
                    total_gold[kind] += 1
                    if v:
                        found_gold[kind] += 1
                        matched.update(pool[i] for i in v)
                    hits.setdefault(kind, []).append({"gold": gold, "matched": [items[pool[i]]["text"] for i in v]})
            matched_items += len(matched)
            total_items += len(items)
            per_meeting[m] = {"items": len(items), "matched_items": len(matched), "gold": hits}
            (out_dir / f"{m}.{source}.json").write_text(json.dumps({"items": items, "judged": hits}, indent=1))
            print(source, m, len(items), "items;", {k: sum(1 for h in v if h["matched"]) for k, v in hits.items()}, flush=True)
        results[source] = {
            "summary_actions_found": f"{found_gold['action']}/{total_gold['action']}",
            "summary_decisions_found": f"{found_gold['decision']}/{total_gold['decision']}",
            "recall_all": round((found_gold["action"] + found_gold["decision"]) / max(1, sum(total_gold.values())), 3),
            "items_extracted": total_items, "items_per_meeting": round(total_items / len(meetings), 1),
            "share_of_items_matching_a_summary_point": round(matched_items / max(1, total_items), 3),
            "proposed_by_the_model": proposed, "dropped_quote_not_in_transcript": dropped,
            "per_meeting": per_meeting}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "actions.json").write_text(json.dumps(results, indent=2))
    for s, r in results.items():
        print(s, {k: v for k, v in r.items() if k != "per_meeting"})


if __name__ == "__main__":
    main()
