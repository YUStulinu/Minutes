"""Diarisation error rate on AMI, with the clustering threshold chosen on the validation meetings.

DER is computed with pyannote.metrics: missed speech + false alarm + speaker confusion, over the
whole meeting, with a 0.25 s forgiveness collar around reference turn boundaries and overlapping
speech scored (the usual AMI setting). Speech regions come from the transcript, so speech that
Whisper did not transcribe counts as missed.

    python -m minutes.evaluate_diarization validation --asr vad    (chooses the threshold)
    python -m minutes.evaluate_diarization test --asr vad          (uses it)

writes models/diarization.json (validation) and results/diarization-<split>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from minutes.ami import MEETINGS, ROOT, read_rttm
from minutes.diarize import Embedder, cluster, cluster_spectral, speech_regions, turns_from_windows, windows

# Average-linkage cosine distances between ECAPA windows of one speaker on a mixed recording are
# large, so the sweep reaches well past 1.
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.50, 1.25, 0.05)]
# Spectral clustering: the share of most similar windows each window keeps as neighbours.
PRUNE = [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]


def load_audio(path: Path) -> np.ndarray:
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    data = data.astype(np.float32) / (32768.0 if data.dtype == np.int16 else 1.0)
    if data.ndim > 1:
        data = data.mean(1)
    assert rate == 16000, f"{path}: {rate} Hz"
    return data


def asr_words(meeting: str, asr: str) -> list[dict]:
    path = ROOT / "data" / "asr" / asr / f"{meeting}.jsonl"
    return [w for line in open(path, encoding="utf-8") if line.strip() for w in json.loads(line)["words"]]


def annotation(turns) -> Annotation:
    a = Annotation()
    for t in turns:
        start, end, speaker = (t.start, t.end, t.speaker) if hasattr(t, "start") else t
        if end > start:
            a[Segment(start, end)] = speaker
    return a


def vad_regions(meeting: str) -> list[tuple[float, float]]:
    """Speech regions from Silero VAD (minutes-asr vad), cached."""
    import subprocess

    from minutes.evaluate_asr import EXE, MODELS
    cache = ROOT / "data" / "vad" / f"{meeting}.jsonl"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        out = subprocess.run([str(EXE), "vad", str(MEETINGS / f"{meeting}.wav"), "--vad-model",
                              str(MODELS / "ggml-silero-v5.1.2.bin")], capture_output=True, text=True, check=True).stdout
        cache.write_text(out)
    return [(r["start"], r["end"]) for r in map(json.loads, cache.read_text().splitlines()) if r["end"] > r["start"]]


def embeddings(meeting: str, asr: str, embedder: Embedder | None, source: str = "words") -> tuple[list, list, np.ndarray]:
    cache = ROOT / "data" / "embeddings" / f"{asr}-{source}" / f"{meeting}.npz"
    regions = speech_regions(asr_words(meeting, asr)) if source == "words" else vad_regions(meeting)
    spans = windows(regions)
    if cache.exists():
        return regions, spans, np.load(cache)["emb"]
    emb = embedder(load_audio(MEETINGS / f"{meeting}.wav"), spans)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, emb=emb)
    return regions, spans, emb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["validation", "test"])
    ap.add_argument("--asr", default="vad", help="which transcripts give the speech regions")
    ap.add_argument("--method", default="spectral", choices=["spectral", "ahc"],
                    help="eigengap spectral clustering, or agglomerative clustering with a distance threshold")
    ap.add_argument("--regions", default="vad", choices=["vad", "words"],
                    help="speech regions from Silero VAD or from the transcript's word timings")
    args = ap.parse_args()
    index = json.loads((MEETINGS / "index.json").read_text())
    meetings = sorted(m for m, v in index.items() if v["split"] == args.split)
    import torch

    embedder = Embedder("cuda" if torch.cuda.is_available() else "cpu")
    data = {m: embeddings(m, args.asr, embedder, args.regions) for m in meetings}
    refs = {m: annotation(read_rttm(MEETINGS / f"{m}.rttm")) for m in meetings}

    def der(threshold: float, detail: bool = False):
        metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
        speakers = {}
        for m in meetings:
            regions, spans, emb = data[m]
            labels = cluster_spectral(emb, threshold) if args.method == "spectral" else cluster(emb, threshold)
            hyp = annotation(turns_from_windows(spans, labels, regions))
            metric(refs[m], hyp, detailed=False)
            speakers[m] = (int(labels.max()) + 1 if len(labels) else 0, len(refs[m].labels()))
        if not detail:
            return abs(metric)
        comp = metric[:]
        total = comp["total"]
        return {"der": round(abs(metric), 4), "missed": round(comp["missed detection"] / total, 4),
                "false_alarm": round(comp["false alarm"] / total, 4), "confusion": round(comp["confusion"] / total, 4),
                "speakers_found_vs_true": speakers,
                "right_speaker_count": sum(a == b for a, b in speakers.values())}

    config = ROOT / "models" / f"diarization-{args.regions}-{args.method}.json"
    if args.split == "validation":
        params = PRUNE if args.method == "spectral" else THRESHOLDS
        sweep = {t: round(der(t), 4) for t in params}
        best = min(sweep, key=sweep.get)
        config.parent.mkdir(exist_ok=True)
        config.write_text(json.dumps({"threshold": best, "method": args.method, "regions": args.regions,
                                      "chosen_on": "AMI validation", "validation_der": sweep[best],
                                      "sweep": sweep}, indent=2))
        print("sweep", sweep, "best", best)
    else:
        best = json.loads(config.read_text())["threshold"]
    out = {"split": args.split, "regions": args.regions, "method": args.method, "meetings": len(meetings),
           "parameter": best, "collar": 0.25, "overlap_scored": True,
           **der(best, detail=True)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"diarization-{args.split}-{args.regions}-{args.method}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "speakers_found_vs_true"}))


if __name__ == "__main__":
    main()
