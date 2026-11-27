"""Who spoke when: speaker embeddings from SpeechBrain's ECAPA-TDNN, clustered.

  1. Speech regions come from the transcript's word timings (no separate voice detector).
  2. Each region is cut into 1.5 s windows every 0.75 s, and each window gets an ECAPA embedding
     (speechbrain/spkrec-ecapa-voxceleb, Apache 2.0).
  3. Agglomerative clustering on cosine distance groups the windows; the distance threshold that
     stops merging is chosen on the AMI validation meetings, never on the test meetings.
  4. Each 0.75 s step takes the label of the window centred on it; short turns are smoothed away.
  5. Each word takes the speaker of the moment it was said.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
SAMPLE_RATE = 16000
WINDOW, STEP = 1.5, 0.75


def load_audio(path: Path) -> np.ndarray:
    """Mono float audio at 16 kHz, whatever the WAV's rate (recordings are often 44.1 or 48 kHz)."""
    from math import gcd

    from scipy.io import wavfile
    from scipy.signal import resample_poly

    rate, data = wavfile.read(path)
    data = data.astype(np.float32) / (32768.0 if data.dtype == np.int16 else 1.0)
    if data.ndim > 1:
        data = data.mean(1)
    if rate != SAMPLE_RATE:
        g = gcd(rate, SAMPLE_RATE)
        data = resample_poly(data, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return data


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


def speech_regions(words: list[dict], gap: float = 0.5, pad: float = 0.1) -> list[tuple[float, float]]:
    """Merges word spans closer than `gap` seconds into regions."""
    regions: list[list[float]] = []
    for w in sorted(words, key=lambda w: w["start"]):
        s, e = max(0.0, w["start"] - pad), w["end"] + pad
        if regions and s - regions[-1][1] <= gap:
            regions[-1][1] = max(regions[-1][1], e)
        else:
            regions.append([s, e])
    return [(s, e) for s, e in regions]


def windows(regions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """1.5 s windows every 0.75 s inside each region (one centred window for a short region)."""
    out = []
    for s, e in regions:
        if e - s <= WINDOW:
            mid = (s + e) / 2
            out.append((max(0.0, mid - WINDOW / 2), mid + WINDOW / 2))
            continue
        t = s
        while t + WINDOW <= e + 1e-6:
            out.append((t, t + WINDOW))
            t += STEP
        if out[-1][1] < e - STEP / 2:
            out.append((e - WINDOW, e))
    return out


class Embedder:
    def __init__(self, device: str):
        from huggingface_hub import snapshot_download
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        local = snapshot_download(ECAPA, revision=ECAPA_REVISION)
        self.model = EncoderClassifier.from_hparams(source=local, savedir=str(Path(local)),
                                                    run_opts={"device": device}, local_strategy=LocalStrategy.NO_LINK)
        self.device = device

    def __call__(self, audio: np.ndarray, spans: list[tuple[float, float]], batch: int = 64) -> np.ndarray:
        import torch

        n = int(WINDOW * SAMPLE_RATE)
        out = []
        for b in range(0, len(spans), batch):
            chunk = np.zeros((len(spans[b:b + batch]), n), dtype=np.float32)
            for i, (s, e) in enumerate(spans[b:b + batch]):
                piece = audio[int(s * SAMPLE_RATE):int(s * SAMPLE_RATE) + n]
                chunk[i, :len(piece)] = piece
            with torch.no_grad():
                emb = self.model.encode_batch(torch.from_numpy(chunk).to(self.device)).squeeze(1)
            out.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 192), np.float32)


def cluster(embeddings: np.ndarray, threshold: float, max_speakers: int = 8) -> np.ndarray:
    """Agglomerative clustering, average linkage on cosine distance, stopped at `threshold`."""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(embeddings) < 2:
        return np.zeros(len(embeddings), dtype=int)
    z = linkage(embeddings, method="average", metric="cosine")
    labels = fcluster(z, t=threshold, criterion="distance") - 1
    if labels.max() + 1 > max_speakers:
        labels = fcluster(z, t=max_speakers, criterion="maxclust") - 1
    # Tiny clusters (under 2% of windows) are folded into the nearest large one.
    counts = np.bincount(labels)
    big = np.where(counts >= max(2, 0.02 * len(labels)))[0]
    if len(big) and len(big) < len(counts):
        centroids = np.stack([embeddings[labels == c].mean(0) for c in big])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        for i in np.where(~np.isin(labels, big))[0]:
            labels[i] = big[int(np.argmax(centroids @ embeddings[i]))]
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def cluster_spectral(embeddings: np.ndarray, prune: float, max_speakers: int = 8) -> np.ndarray:
    """Spectral clustering with the number of speakers read from the eigengap (as in Park et al.,
    "Auto-tuning spectral clustering for speaker diarization", 2019): each window keeps only its
    `prune` share of most similar neighbours, the Laplacian's smallest eigenvalues are inspected,
    and the biggest gap among the first `max_speakers` sets the count."""
    from sklearn.cluster import KMeans

    n = len(embeddings)
    if n < 4:
        return np.zeros(n, dtype=int)
    sim = np.clip(embeddings @ embeddings.T, 0, 1)
    keep = max(1, int(prune * n))
    cutoff = -np.partition(-sim, keep - 1, axis=1)[:, keep - 1:keep]
    a = np.where(sim >= cutoff, sim, 0.0)
    a = (a + a.T) / 2
    np.fill_diagonal(a, 0)
    deg = a.sum(1)
    lap = np.diag(deg) - a
    vals, vecs = np.linalg.eigh(lap)
    gaps = np.diff(vals[: max_speakers + 1])
    k = int(np.argmax(gaps)) + 1
    if k < 2:
        return np.zeros(n, dtype=int)
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(vecs[:, :k])


def turns_from_windows(spans: list[tuple[float, float]], labels: np.ndarray, regions: list[tuple[float, float]],
                       min_turn: float = 0.5) -> list[Turn]:
    """Speaker turns: inside each region, every moment takes the label of the nearest window centre."""
    centres = np.array([(s + e) / 2 for s, e in spans])
    turns: list[Turn] = []
    for rs, re_ in regions:
        t = rs
        while t < re_:
            step_end = min(t + STEP / 2, re_)
            mid = (t + step_end) / 2
            label = f"S{int(labels[int(np.argmin(np.abs(centres - mid)))])}" if len(centres) else "S0"
            if turns and turns[-1].speaker == label and abs(turns[-1].end - t) < 1e-6:
                turns[-1].end = step_end
            else:
                turns.append(Turn(t, step_end, label))
            t = step_end
    # A turn shorter than min_turn between two turns of one speaker is a blip: give it to them.
    for i in range(1, len(turns) - 1):
        if turns[i].end - turns[i].start < min_turn and turns[i - 1].speaker == turns[i + 1].speaker \
                and turns[i - 1].end == turns[i].start:
            turns[i].speaker = turns[i - 1].speaker
    merged: list[Turn] = []
    for tr in turns:
        if merged and merged[-1].speaker == tr.speaker and abs(merged[-1].end - tr.start) < 1e-6:
            merged[-1].end = tr.end
        else:
            merged.append(Turn(tr.start, tr.end, tr.speaker))
    return merged


def speaker_at(turns: list[Turn], t: float) -> str:
    best, dist = "S0", float("inf")
    for tr in turns:
        if tr.start <= t <= tr.end:
            return tr.speaker
        d = min(abs(t - tr.start), abs(t - tr.end))
        if d < dist:
            best, dist = tr.speaker, d
    return best


def attribute(segments: list[dict], turns: list[Turn]) -> list[dict]:
    """Splits transcript segments into speaker-labelled lines, word by word."""
    lines: list[dict] = []
    for seg in segments:
        for w in seg.get("words", []):
            spk = speaker_at(turns, (w["start"] + w["end"]) / 2)
            if lines and lines[-1]["speaker"] == spk and w["start"] - lines[-1]["end"] < 2.0:
                lines[-1]["text"] += " " + w["w"]
                lines[-1]["end"] = w["end"]
            else:
                lines.append({"speaker": spk, "start": w["start"], "end": w["end"], "text": w["w"]})
    for line in lines:
        line["text"] = " ".join(line["text"].split())
    return lines
