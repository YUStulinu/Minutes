"""Turns a meeting recording into minutes: transcript, speakers, decisions and action items.

    python -m minutes.process meeting.wav [--asr meeting.jsonl] [--out meeting.minutes.json] [--no-llm]

Without --asr the recording is transcribed with minutes-asr first (the desktop app passes the
transcript it already made live). Progress goes to stderr as JSON lines {"stage": ...}, so the
app can show it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from minutes.ami import ROOT


def stage(name: str, **extra) -> None:
    print(json.dumps({"stage": name, **extra}), file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", type=Path)
    ap.add_argument("--asr", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--llm", default="http://127.0.0.1:8095")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()
    out = args.out or args.wav.with_suffix(".minutes.json")
    t0 = time.time()

    from minutes.evaluate_asr import EXE, MODELS
    asr = args.asr
    if asr is None:
        stage("transcribing")
        asr = args.wav.with_suffix(".jsonl")
        with open(asr, "w", encoding="utf-8") as f:
            subprocess.run([str(EXE), "file", str(args.wav), "--model", str(MODELS / "ggml-large-v3-turbo.bin"),
                            "--vad-model", str(MODELS / "ggml-silero-v5.1.2.bin")], stdout=f, stderr=subprocess.DEVNULL,
                           check=True)
    segments = [json.loads(l) for l in open(asr, encoding="utf-8", errors="replace") if l.strip()]

    stage("separating speakers")
    import torch
    from minutes.diarize import (Embedder, attribute, cluster, cluster_spectral, load_audio, speech_regions,
                                 turns_from_windows, windows)
    # The settings chosen on the AMI validation meetings (minutes.evaluate_diarization).
    config_path = ROOT / "models" / "diarization.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {"method": "spectral", "regions": "vad", "threshold": 0.02}
    if config["regions"] == "vad":
        out_vad = subprocess.run([str(EXE), "vad", str(args.wav), "--vad-model", str(MODELS / "ggml-silero-v5.1.2.bin")],
                                 capture_output=True, text=True, check=True).stdout
        regions = [(r["start"], r["end"]) for r in map(json.loads, out_vad.splitlines()) if r["end"] > r["start"]]
    else:
        regions = speech_regions([w for s in segments for w in s["words"]])
    spans = windows(regions)
    emb = Embedder("cuda" if torch.cuda.is_available() else "cpu")(load_audio(args.wav), spans)
    if config["method"] == "spectral":
        labels = cluster_spectral(emb, config["threshold"])
    else:
        labels = cluster(emb, config["threshold"])
    turns = turns_from_windows(spans, labels, regions)
    lines = attribute(segments, turns)

    items, info = [], {}
    if not args.no_llm:
        stage("finding decisions and action items")
        from minutes.extract import extract, to_json
        found, info = extract(lines, args.llm)
        items = to_json(found)
    speakers = sorted({l["speaker"] for l in lines})
    result = {"recording": str(args.wav), "duration": max((l["end"] for l in lines), default=0.0),
              "speakers": speakers, "lines": lines, "items": items, "extraction": info,
              "seconds": round(time.time() - t0, 1)}
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    stage("done", out=str(out))


if __name__ == "__main__":
    main()
