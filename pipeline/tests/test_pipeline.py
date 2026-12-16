import numpy as np

from minutes import ami
from minutes.diarize import Turn, attribute, cluster, speech_regions, turns_from_windows, windows
from minutes.extract import anchor, chunks, norm


def test_speech_regions_merge_close_words():
    words = [{"start": 0.0, "end": 0.5}, {"start": 0.7, "end": 1.0}, {"start": 3.0, "end": 3.4}]
    assert speech_regions(words, gap=0.5, pad=0.0) == [(0.0, 1.0), (3.0, 3.4)]


def test_windows_cover_long_and_short_regions():
    w = windows([(0.0, 3.0), (10.0, 10.6)])
    assert w[0] == (0.0, 1.5) and w[1] == (0.75, 2.25)
    assert w[-1][1] - w[-1][0] == 1.5 and 10.0 < (w[-1][0] + w[-1][1]) / 2 < 10.6


def test_clustering_separates_speakers_and_absorbs_strays():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=192), rng.normal(size=192)
    emb = np.stack([a + 0.1 * rng.normal(size=192) for _ in range(40)] + [b + 0.1 * rng.normal(size=192) for _ in range(40)])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = cluster(emb, threshold=0.5)
    assert labels.max() == 1
    assert len(set(labels[:40])) == 1 and len(set(labels[40:])) == 1 and labels[0] != labels[40]


def test_turns_and_attribution():
    spans = [(0.0, 1.5), (0.75, 2.25), (1.5, 3.0), (2.25, 3.75)]
    labels = np.array([0, 0, 1, 1])
    turns = turns_from_windows(spans, labels, [(0.0, 3.75)])
    assert [t.speaker for t in turns] == ["S0", "S1"]
    segs = [{"words": [{"w": "hello", "start": 0.2, "end": 0.6}, {"w": "there", "start": 0.7, "end": 1.0},
                       {"w": "hi", "start": 3.2, "end": 3.5}]}]
    lines = attribute(segs, [Turn(0.0, 2.0, "S0"), Turn(2.0, 4.0, "S1")])
    assert [(l["speaker"], l["text"]) for l in lines] == [("S0", "hello there"), ("S1", "hi")]


def test_quotes_are_anchored_or_rejected():
    lines = [{"speaker": "S0", "start": 1, "end": 5, "text": "Okay so I think we should, um, go with the rubber case."},
             {"speaker": "S1", "start": 6, "end": 9, "text": "Fine, I'll draw it up by Friday."}]
    assert anchor("we should go with the rubber case", lines)["speaker"] == "S0"
    assert anchor("I'll draw it up by Friday", lines)["start"] == 6
    assert anchor("we decided to use titanium", lines) is None
    assert anchor("ok", lines) is None  # too short to mean anything
    assert norm("Fine, I'll draw!") == "fine i'll draw"


def test_a_quote_with_a_changed_number_or_negation_is_rejected():
    from minutes.quotes import find

    lines = [{"speaker": "A", "start": 0, "end": 5, "text": "Okay so we will not launch the new remote in June, the budget is too tight."},
             {"speaker": "B", "start": 5, "end": 9, "text": "Right, and the price stays at 15 euros per unit for the first batch."},
             {"speaker": "C", "start": 9, "end": 12, "text": "Let's meet again in five weeks to review it."}]
    assert find("we will not launch the new remote in June", lines) is not None
    assert find("we will launch the new remote in June the budget is too tight", lines) is None  # "not" dropped
    assert find("the price stays at 15 euros per unit", lines) is not None
    assert find("the price stays at 25 euros per unit", lines) is None
    assert find("let's meet again in four weeks", lines) is None


def test_items_from_elsewhere_are_checked_against_the_transcript():
    from minutes.check import check

    lines = [{"speaker": "S0", "start": 1, "end": 5, "text": "Okay so I think we should, um, go with the rubber case."},
             {"speaker": "S1", "start": 6, "end": 9, "text": "Fine, I'll draw it up by Friday."}]
    out = check([{"type": "action", "text": "S1 draws it up by Friday", "quote": "I'll draw it up by Friday"},
                 {"type": "decision", "text": "Titanium case", "quote": "we decided to use titanium"},
                 {"type": "decision", "text": "Rubber case", "quote": "we should go with the rubber case"}], lines)
    assert [i["text"] for i in out["kept"]] == ["Rubber case", "S1 draws it up by Friday"]  # in meeting order
    assert out["kept"][1]["speaker"] == "S1" and out["kept"][1]["start"] == 6
    assert [i["text"] for i in out["dropped"]] == ["Titanium case"]

    # A quote across a speaker cut is found, and names both speakers.
    cut = [{"speaker": "S2", "start": 39, "end": 41, "text": "And are we happy with the cost in"},
           {"speaker": "S1", "start": 42, "end": 44, "text": "that? Yeah, yeah, that was feasible."}]
    out = check([{"type": "decision", "text": "Cost is fine", "quote": "are we happy with the cost in that? Yeah, that was feasible"}], cut)
    assert out["kept"][0]["speaker"] == "S2, S1" and out["kept"][0]["start"] == 39 and out["kept"][0]["end"] == 44


def test_audio_at_other_rates_becomes_16_khz(tmp_path):
    from scipy.io import wavfile

    from minutes.diarize import load_audio

    t = np.arange(48000) / 48000  # one second of a 440 Hz tone at 48 kHz, stereo
    tone = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    wavfile.write(tmp_path / "a.wav", 48000, np.stack([tone, tone], 1))
    audio = load_audio(tmp_path / "a.wav")
    assert audio.ndim == 1 and len(audio) == 16000
    assert abs(float(np.abs(audio).max()) - 0.5) < 0.02


def test_chunks_overlap_and_cover_everything():
    lines = [{"text": "w " * 100, "start": i, "end": i + 1, "speaker": "S0"} for i in range(40)]
    parts = chunks(lines, words=1500, overlap=200)
    assert parts[0][0] is lines[0] and parts[-1][-1] is lines[-1]
    assert all(sum(len(l["text"].split()) for l in p) <= 1600 for p in parts)
    assert parts[1][0]["start"] < parts[0][-1]["start"]  # overlapping


def test_ami_summary_and_rttm(tmp_path, monkeypatch):
    abstractive = tmp_path / "ami" / "abstractive"
    abstractive.mkdir(parents=True)
    (abstractive / "X1.abssumm.xml").write_text(
        '<?xml version="1.0"?><nite:root xmlns:nite="http://nite.sourceforge.net/">'
        "<abstract><sentence>They met.</sentence></abstract>"
        "<actions><sentence>The group will prepare.</sentence></actions>"
        "<decisions><sentence>NA.</sentence></decisions></nite:root>")
    monkeypatch.setattr(ami, "RAW", tmp_path)
    assert ami.summary("X1") == {"actions": ["The group will prepare."], "decisions": [], "abstract": ["They met."]}
    assert ami.summary("missing") is None
    path = tmp_path / "x.rttm"
    ami.write_rttm(path, "X1", [(0.5, 2.0, "A"), (3.0, 3.0, "B")])
    assert ami.read_rttm(path) == [(0.5, 2.0, "A")]


def test_light_install_scores_like_rapidfuzz(monkeypatch):
    """Without rapidfuzz (the light install), quotes are kept and dropped the same way."""
    import importlib
    import sys

    from rapidfuzz.fuzz import partial_ratio as rf
    monkeypatch.setitem(sys.modules, "rapidfuzz.fuzz", None)
    monkeypatch.setitem(sys.modules, "rapidfuzz", None)
    import minutes.quotes as q
    pure = importlib.reload(q)
    try:
        assert pure.partial_ratio is not rf
        texts = ["okay so i think we should um go with the rubber case", "fine i'll draw it up by friday",
                 "and are we happy with the cost in that yeah yeah that was feasible"]
        quotes = ["we should go with the rubber case", "i'll draw it up by friday", "we decided to use titanium",
                  "are we happy with the cost in that yeah that was feasible", "we should go with the plastic case"]
        for t in texts:
            for s in quotes:
                assert (pure.partial_ratio(s, t) >= 90) == (rf(s, t) >= 90), (s, t)
        lines = [{"speaker": "", "start": 1, "end": 5, "text": "Okay so I think we should, um, go with the rubber case."}]
        out = pure.check([{"type": "decision", "text": "Rubber", "quote": "we should go with the rubber case"},
                          {"type": "decision", "text": "Titanium", "quote": "we decided to use titanium"}], lines)
        assert [i["text"] for i in out["kept"]] == ["Rubber"] and [i["text"] for i in out["dropped"]] == ["Titanium"]
    finally:
        monkeypatch.undo()
        importlib.reload(q)


def test_light_transcript_lines_have_no_speakers():
    from minutes.lite import MODELS, lines_of

    segs = [{"start": 0.0, "end": 2.5, "text": "  Hello   there. ", "words": []}, {"start": 3, "end": 4, "text": " "}]
    assert lines_of(segs) == [{"speaker": "", "start": 0.0, "end": 2.5, "text": "Hello there."}]
    assert MODELS["large-v3-turbo"][1] == "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"  # = fetch-deps.sh


def test_minutes_markdown_becomes_a_word_document(tmp_path):
    import zipfile
    import xml.dom.minidom
    from minutes.docx import markdown_to_docx
    md = ("# Weekly sync\n\n**Date:** 2026-12-11 · 32 min\n\n## Decisions\n\n- Ship v2 on **Friday** [12:40]\n"
          "- Budget stays at 5 < 6 & more\n\n## Action items\n\n1. Kate sends the report by Monday [20:15]\n")
    out = tmp_path / "m.docx"
    assert markdown_to_docx(md, out) == 7
    with zipfile.ZipFile(out) as z:
        doc = z.read("word/document.xml").decode("utf-8")
        for part in z.namelist():
            if part.endswith(".xml") or part.endswith(".rels"):
                xml.dom.minidom.parseString(z.read(part))   # every part is well-formed XML
    assert 'w:val="Heading1"' in doc and "Weekly sync" in doc
    assert "5 &lt; 6 &amp; more" in doc and "<w:b/>" in doc and 'w:numId w:val="2"' in doc


def test_talk_time():
    from minutes.lite import talk_time
    lines = [{"speaker": "S0", "start": 0.0, "end": 30.0, "text": "a"}, {"speaker": "S1", "start": 30.0, "end": 40.0, "text": "b"},
             {"speaker": "S0", "start": 40.0, "end": 50.0, "text": "c"}]
    r = talk_time(lines)
    assert r["total_seconds"] == 50.0
    assert [(d["speaker"], d["seconds"], d["share"], d["turns"]) for d in r["speakers"]] == [("S0", 40.0, 80.0, 2), ("S1", 10.0, 20.0, 1)]
    assert talk_time([{"speaker": "", "start": 0, "end": 5, "text": "x"}])["speakers"] == []
