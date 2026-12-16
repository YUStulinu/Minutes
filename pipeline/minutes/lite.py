"""The light install: a transcript with timestamps, then the quote check, with nothing but Python's
standard library and the minutes-asr program from a release. No PyTorch, no GPU, no 1.6 GB model.

    python -m minutes.lite transcribe meeting.wav [--model small] [--language en]
    python -m minutes.lite check meeting.minutes.json items.json
    python -m minutes.lite docx meeting.minutes.md [meeting.docx]

`transcribe` downloads the Whisper model on first use (checked against its SHA-256) and writes
meeting.minutes.json in the same shape minutes.process writes, without speaker labels: telling
voices apart needs the full install. Progress goes to stderr.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from minutes.quotes import check

HERE = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"
REV = "5359861c739e955e79d9a303bcbc70fb988958b1"  # whisper.cpp's model repository, pinned
# name: (file, SHA-256, size in MB)
MODELS = {
    "tiny": ("ggml-tiny.bin", "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21", 78),
    "base": ("ggml-base.bin", "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe", 148),
    "small": ("ggml-small.bin", "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b", 488),
    "medium": ("ggml-medium.bin", "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208", 1534),
    "large-v3-turbo": ("ggml-large-v3-turbo.bin", "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69", 1625),
}
VAD = ("ggml-silero-v5.1.2.bin", "29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf",
       f"{HF}/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v5.1.2.bin")


def say(**msg) -> None:
    print(json.dumps(msg), file=sys.stderr, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, digest: str, dest: Path) -> Path:
    """dest, downloaded once and checked; a file that fails the check is deleted."""
    if dest.exists() and sha256(dest) == digest:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    say(stage="downloading", file=dest.name)
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if sha256(part) != digest:
        part.unlink()
        sys.exit(f"{dest.name}: the download does not match its SHA-256; try again")
    part.replace(dest)
    return dest


def find_asr(given: Path | None) -> Path:
    exe = "minutes-asr.exe" if os.name == "nt" else "minutes-asr"
    tries = [given, Path(os.environ["MINUTES_ASR"]) if os.environ.get("MINUTES_ASR") else None,
             HERE / exe, HERE.parent / "asr" / "build" / "Release" / exe, HERE.parent / "asr" / "build" / exe]
    for p in tries:
        if p is not None and p.is_file():
            return p
    sys.exit(f"{exe} not found: put it next to the minutes folder, or set MINUTES_ASR to its path")


def lines_of(segments: list[dict]) -> list[dict]:
    """Transcript lines without speakers: one per segment, as minutes.process writes them."""
    out = []
    for s in segments:
        text = " ".join(s.get("text", "").split())
        if text:
            out.append({"speaker": "", "start": float(s["start"]), "end": float(s["end"]), "text": text})
    return out


def transcribe(wav: Path, model: str, language: str, asr: Path | None, models: Path, out: Path) -> dict:
    exe = find_asr(asr)
    name, digest, _ = MODELS[model]
    m = fetch(f"{HF}/ggerganov/whisper.cpp/resolve/{REV}/{name}", digest, models / name)
    vad = fetch(VAD[2], VAD[1], models / VAD[0])
    say(stage="transcribing", model=model)
    r = subprocess.run([str(exe), "file", str(wav), "--model", str(m), "--vad-model", str(vad), "--language", language],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")  # Whisper can split a character between two segments
    if r.returncode != 0:
        sys.exit(f"minutes-asr failed: {r.stderr.strip()[-500:]}")
    lines = lines_of([json.loads(l) for l in r.stdout.splitlines() if l.strip()])
    result = {"recording": str(wav), "duration": max((l["end"] for l in lines), default=0.0), "speakers": [],
              "speaker_separation": False, "model": model, "lines": lines, "items": []}
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    say(stage="done", out=str(out), lines=len(lines))
    return result


def talk_time(lines: list) -> dict:
    """Who spoke how long: each speaker label's total seconds, share of the speaking time and turns."""
    per: dict = {}
    for l in lines:
        s = l.get("speaker") or ""
        if not s:
            continue
        d = per.setdefault(s, {"speaker": s, "seconds": 0.0, "turns": 0})
        d["seconds"] += max(0.0, float(l["end"]) - float(l["start"]))
        d["turns"] += 1
    total = sum(d["seconds"] for d in per.values())
    rows = sorted(per.values(), key=lambda d: -d["seconds"])
    for d in rows:
        d["share"] = round(100 * d["seconds"] / total, 1) if total else 0.0
        d["seconds"] = round(d["seconds"], 1)
    if not rows:
        return {"speakers": [], "note": "no speaker labels in this transcript (the light install has none; the full install adds them)"}
    return {"speakers": rows, "total_seconds": round(total, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m minutes.lite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe", help="a WAV recording to <name>.minutes.json")
    t.add_argument("wav", type=Path)
    t.add_argument("--model", choices=list(MODELS), default="small",
                   help="Whisper size: bigger is more accurate and slower (default small, 488 MB)")
    t.add_argument("--language", default="auto", help="en, de, fr, ... or auto (default)")
    t.add_argument("--asr", type=Path, help="the minutes-asr program (default: found next to this folder)")
    t.add_argument("--models", type=Path, default=Path(os.environ.get("MINUTES_MODELS", HERE / "models")),
                   help="where models are kept (default: models/ next to this folder)")
    t.add_argument("--out", type=Path)
    c = sub.add_parser("check", help="keep only the items whose quote is in the transcript")
    c.add_argument("minutes", type=Path)
    c.add_argument("items", type=Path)
    s = sub.add_parser("talktime", help="how long each speaker spoke (full install: speaker labels)")
    s.add_argument("minutes", type=Path)
    d = sub.add_parser("docx", help="minutes written in Markdown to a Word document")
    d.add_argument("markdown", type=Path)
    d.add_argument("out", type=Path, nargs="?")
    a = ap.parse_args()
    if a.cmd == "transcribe":
        if not a.wav.is_file():
            sys.exit(f"no such file: {a.wav}")
        transcribe(a.wav, a.model, a.language, a.asr, a.models, a.out or a.wav.with_suffix(".minutes.json"))
    elif a.cmd == "talktime":
        print(json.dumps(talk_time(json.loads(a.minutes.read_text(encoding="utf-8"))["lines"]), indent=1, ensure_ascii=False))
    elif a.cmd == "docx":
        from minutes.docx import markdown_to_docx
        if not a.markdown.is_file():
            sys.exit(f"no such file: {a.markdown}")
        out = a.out or a.markdown.with_suffix(".docx")
        n = markdown_to_docx(a.markdown.read_text(encoding="utf-8"), out)
        print(json.dumps({"docx": str(out.resolve()), "paragraphs": n}))
    else:
        items = json.loads(a.items.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            sys.exit("items.json must be a JSON list of {type, text, quote}")
        lines = json.loads(a.minutes.read_text(encoding="utf-8"))["lines"]
        print(json.dumps(check(items, lines), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
