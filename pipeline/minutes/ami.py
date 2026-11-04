"""The AMI Meeting Corpus (CC BY 4.0) as Minutes uses it.

  audio      the headset mix of each meeting, from the Hugging Face copy diarizers-community/ami
             (whole meetings with speaker turns)
  words      the manual word-level transcript (ami_public_manual_1.6.2: words/*.words.xml)
  summaries  the manual abstractive summaries, whose "actions" and "decisions" sections list what
             the meeting agreed to do (abstractive/*.abssumm.xml; scenario meetings only)

    python -m minutes.ami   writes data/meetings/<id>.wav, <id>.rttm and data/meetings/index.json
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MEETINGS = ROOT / "data" / "meetings"
NITE = "{http://nite.sourceforge.net/}"


def words(meeting: str) -> list[dict]:
    """The reference words of a meeting, all speakers, in time order (no punctuation)."""
    out = []
    for path in sorted((RAW / "ami" / "words").glob(f"{meeting}.*.words.xml")):
        speaker = path.name.split(".")[1]
        for w in ET.parse(path).getroot():
            if w.tag != "w" or w.get("punc") == "true" or w.text is None:
                continue
            start, end = w.get("starttime"), w.get("endtime")
            if start is None or end is None:
                continue
            out.append({"w": w.text.strip(), "start": float(start), "end": float(end), "speaker": speaker})
    out.sort(key=lambda w: (w["start"], w["speaker"]))
    return out


def summary(meeting: str) -> dict[str, list[str]] | None:
    """The actions and decisions of a meeting's abstractive summary ("NA." entries dropped)."""
    path = RAW / "ami" / "abstractive" / f"{meeting}.abssumm.xml"
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    out: dict[str, list[str]] = {"actions": [], "decisions": [], "abstract": []}
    for section in root:
        if section.tag in out:
            for s in section.iter("sentence"):
                text = " ".join((s.text or "").split())
                # Sections with nothing to report say "NA.", "N/A" or "*NA*".
                if text and not re.fullmatch(r"\W*N/?A\W*", text, re.I):
                    out[section.tag].append(text)
    return out


def write_rttm(path: Path, meeting: str, turns: list[tuple[float, float, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for start, end, speaker in turns:
            if end > start:
                f.write(f"SPEAKER {meeting} 1 {start:.3f} {end - start:.3f} <NA> <NA> {speaker} <NA> <NA>\n")


def read_rttm(path: Path) -> list[tuple[float, float, str]]:
    turns = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if p and p[0] == "SPEAKER":
            turns.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return turns


def main() -> None:
    import pyarrow.parquet as pq

    MEETINGS.mkdir(parents=True, exist_ok=True)
    index = {}
    for split in ("validation", "test"):
        for f in sorted((RAW / "ami-audio").glob(f"{split}-*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1):
                row = {k: batch.column(k)[0].as_py() for k in batch.schema.names}
                meeting = row["audio"]["path"].split(".")[0]
                (MEETINGS / f"{meeting}.wav").write_bytes(row["audio"]["bytes"])
                turns = list(zip(row["timestamps_start"], row["timestamps_end"], row["speakers"]))
                write_rttm(MEETINGS / f"{meeting}.rttm", meeting, turns)
                ref = words(meeting)
                (MEETINGS / f"{meeting}.words.json").write_text(json.dumps(ref))
                summ = summary(meeting)
                index[meeting] = {"split": split, "speakers": len(set(row["speakers"])),
                                  "seconds": round(max(row["timestamps_end"]), 1), "words": len(ref),
                                  "actions": len(summ["actions"]) if summ else None,
                                  "decisions": len(summ["decisions"]) if summ else None}
                if summ:
                    (MEETINGS / f"{meeting}.summary.json").write_text(json.dumps(summ, indent=1))
                print(meeting, index[meeting], flush=True)
    (MEETINGS / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
