"""Transcribes the AMI meetings with minutes-asr and measures the word error rate.

The reference is AMI's manual word-level transcript, all speakers in time order; hypothesis and
reference both go through Whisper's English text normaliser (numbers, spellings, fillers like
"uh"), as Whisper's own evaluations do. WER is counted over all words of a split.

    python -m minutes.evaluate_asr validation|test [--vad] [--name label]

writes data/asr/<label>/<meeting>.jsonl and results/asr-<split>-<label>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

from minutes.ami import MEETINGS, ROOT

# MINUTES_ASR points to a prebuilt minutes-asr (a release download), as it does for the app.
if os.environ.get("MINUTES_ASR"):
    EXE = Path(os.environ["MINUTES_ASR"])
else:
    EXE = ROOT / "asr" / "build" / "Release" / "minutes-asr.exe"
    if not EXE.exists():
        EXE = ROOT / "asr" / "build" / "minutes-asr"
MODELS = ROOT / "third_party" / "models"
normalise = EnglishTextNormalizer()


def transcribe(meeting: str, out: Path, vad: bool) -> float:
    cmd = [str(EXE), "file", str(MEETINGS / f"{meeting}.wav"), "--model", str(MODELS / "ggml-large-v3-turbo.bin")]
    if vad:
        cmd += ["--vad-model", str(MODELS / "ggml-silero-v5.1.2.bin")]
    t0 = time.time()
    part = out.with_suffix(".part")  # renamed when complete, so an interrupted run is redone
    with open(part, "w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.DEVNULL, check=True)
    part.replace(out)
    return time.time() - t0


def load_hypothesis(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["validation", "test"])
    ap.add_argument("--vad", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    label = args.name or ("vad" if args.vad else "plain")
    out_dir = ROOT / "data" / "asr" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((MEETINGS / "index.json").read_text())
    meetings = sorted(m for m, v in index.items() if v["split"] == args.split)
    refs, hyps, per_meeting = [], [], {}
    audio = compute = 0.0
    for m in meetings:
        out = out_dir / f"{m}.jsonl"
        if not out.exists():
            compute += transcribe(m, out, args.vad)
        audio += index[m]["seconds"]
        ref = normalise(" ".join(w["w"] for w in json.loads((MEETINGS / f"{m}.words.json").read_text())))
        hyp = normalise(" ".join(s["text"] for s in load_hypothesis(out)))
        refs.append(ref)
        hyps.append(hyp)
        per_meeting[m] = round(jiwer.wer(ref, hyp), 4)
        print(m, per_meeting[m], flush=True)
    o = jiwer.process_words(refs, hyps)
    n = o.hits + o.substitutions + o.deletions
    result = {"split": args.split, "setting": label, "meetings": len(meetings), "audio_hours": round(audio / 3600, 2),
              "wer": round(o.wer, 4), "substitutions": round(o.substitutions / n, 4), "deletions": round(o.deletions / n, 4),
              "insertions": round(o.insertions / n, 4), "reference_words": n, "per_meeting": per_meeting}
    if compute:
        result["real_time_factor"] = round(compute / audio, 4)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"asr-{args.split}-{label}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "per_meeting"}))


if __name__ == "__main__":
    sys.exit(main())
