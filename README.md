# Minutes

> **Use it from your AI agent.** The [Meeting Minutes, Meeting Notes & Summary with Action Items](https://agensi.io/skills/meeting-minutes-meeting-notes-summary-with-action-items) skill on Agensi teaches Claude Code, Codex, Cursor and other agents to run it for you. Also on [Payhip](https://payhip.com/b/RAIq4), [Gumroad](https://iustinprodan.gumroad.com/l/aktcli) and [AgentAlley](https://agentalley.io/item/?slug=minutes-meeting-recording-to-verified-minutes).

> **Try it free first.** [Minutes Lite](https://agensi.io/skills/free-meeting-minutes-from-transcript-decisions-actions) is a free, instructions-only version: paste your input and your agent does the core job, nothing to install. Also on [Payhip](https://payhip.com/b/LgjFO), [Gumroad](https://iustinprodan.gumroad.com/l/minutes-lite) and [AgentAlley](https://agentalley.io/item/?slug=minutes-lite-free-minutes-from-a-transcript).

Minutes turns a meeting into minutes, entirely on your own computer:

- a transcript, written live while people speak;
- who said what;
- the decisions taken and the action items agreed, each tied to the exact words in the transcript and playable from the recording.

No audio or text leaves the machine. Each step is measured on the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

![The desktop app with an AMI meeting](docs/app.png)

| Part | Language | What it does |
|---|---|---|
| `asr/` | C++ | `minutes-asr`, built on [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (v1.9.5, CUDA when available). It transcribes a file with word timings, finds speech regions with Silero VAD, or listens to the microphone ([miniaudio](https://miniaud.io)) and transcribes each utterance as soon as the speaker pauses. Output is JSON lines. |
| `pipeline/` | Python | Speaker separation with SpeechBrain's ECAPA-TDNN embeddings and spectral clustering. Decisions and action items come from a local language model, each tied to a quote that must be found in the transcript. Also holds every evaluation. |
| `app/` | TypeScript, Electron | The desktop app: record or open a meeting, watch the transcript appear, name the speakers, click any quote to hear it, and export the minutes as Markdown. |

## How it works

1. **Transcription.**
   - Whisper large-v3-turbo runs in whisper.cpp, about 30 times faster than real time on an RTX 2060.
   - Silero VAD inside whisper.cpp skips silences, which keeps the model from inventing words in quiet stretches.
   - whisper.cpp maps segment times back to the original audio after VAD, but leaves word times on the shortened audio. `minutes-asr` spreads each segment's words over its real span.
   - **Live**, an energy-based segmenter cuts the microphone stream at pauses (600 ms) or after 25 s of continuous speech, and each piece is transcribed at once.
2. **Who spoke when.**
   - Silero VAD gives the speech regions (`minutes-asr vad`).
   - Every 0.75 s, a 1.5 s window gets an ECAPA speaker embedding.
   - Spectral clustering ([Park et al., 2019](https://arxiv.org/abs/2003.02405)) prunes each window's affinities to its closest 2%. It reads the number of speakers from the largest gap in the Laplacian's eigenvalues and groups the windows.
   - Every word takes the speaker of the moment it was said.
   - All of these choices were made on the AMI validation meetings (see below).
3. **Decisions and action items.**
   - Qwen2.5-7B-Instruct, running locally in llama.cpp, reads the transcript in overlapping parts. It lists decisions and action items, each with a quote copied from the transcript.
   - Each quote is looked up in the transcript, with case and punctuation ignored and a 90% fuzzy match accepted. An item whose quote is not there is dropped.
   - A found quote gives the item its speaker and its time in the recording.

## Results on the AMI Meeting Corpus

The test set is AMI's standard 16 test meetings: EN2002, ES2004, IS1009 and TS3003, four sessions each, 8.9 hours of headset-mix audio. Every setting was chosen on the 18 validation meetings, 9.4 hours. All the scripts are in `pipeline/minutes/`, and their outputs are in `results/`.

### Transcription (`python -m minutes.evaluate_asr`)

Word error rate against AMI's manual transcript. Both sides go through Whisper's English normaliser (numbers, spellings, fillers).

| | WER | Substitutions | Deletions | Insertions |
|---|---|---|---|---|
| Validation, without VAD | 22.0% | 4.5% | 14.2% | 3.4% |
| Validation, with Silero VAD (chosen) | 21.4% | 3.9% | 16.0% | 1.5% |
| **Test, with Silero VAD** | **24.3%** | 4.7% | 18.2% | 1.4% |

Most errors are words left out: Whisper skips much of the overlapping speech and short backchannels ("yeah", "mm-hmm") that AMI's annotators transcribed. VAD trades a few more deletions for half the invented insertions.

### Who spoke when (`python -m minutes.evaluate_diarization`)

The diarisation error rate is measured with pyannote.metrics: missed speech + false alarm + speaker confusion. Overlapping speech is scored, and boundaries get a 0.25 s collar.

| Validation meetings | DER | Right number of speakers |
|---|---|---|
| Speech regions from word timings, agglomerative clustering | 44.7% | 6 of 18 |
| Speech regions from word timings, spectral clustering | 32.8% | 2 of 18 |
| Silero VAD regions, agglomerative clustering | 30.7% | 10 of 18 |
| **Silero VAD regions, spectral clustering (chosen)** | **23.5%** | **17 of 18** |

**On the test meetings, DER is 27.6%:**

| Component | Share |
|---|---|
| Missed speech | 26.1% |
| False alarm | 0.4% |
| Speaker confusion | 1.2% |

The right number of speakers was found for 15 of 16 meetings. Nearly all the error is missed speech, and most of it is overlap: a method that gives each moment one speaker cannot cover a second voice. When Minutes says who spoke, it is rarely wrong.

The first attempt took speech regions from Whisper's word timings, and its clustering threshold sweep was flat because every setting hit the eight-speaker cap. Both problems showed up on validation before any test result was looked at.

### Decisions and action items (`python -m minutes.evaluate_actions`)

**What the reference is.** AMI's annotators wrote an abstractive summary of each scenario meeting, with "decisions" and "actions" sections. The 12 test meetings that have one list 62 decisions and 18 actions. That is a small reference, so read the figures as rough.

**How matching was judged.** Whether an extracted item states the same thing as a summary sentence was judged by the same local model. In a hand check of its verdicts on three meetings (26 summary points, TS3003b, IS1009b and ES2004d), I disagreed with it once: it matched "the speech recognition component … was added to the prototype" with the extracted "voice recognition will be removed".

**The two runs.** Extraction ran twice:

- **pipeline:** on Minutes' own transcript and speakers;
- **reference:** on AMI's manual transcript, to show what transcription errors cost.

| | Summary decisions found | Summary actions found | Items extracted per meeting | Items matching a summary point |
|---|---|---|---|---|
| Pipeline (Whisper + diarisation) | 21 of 62 | 6 of 18 | 9.5 | 34% |
| Manual transcript | 13 of 62 | 6 of 18 | 8.2 | 23% |

**What the figures mean.** On Minutes' own transcripts, a third of the points AMI's annotators thought worth summarising were found (27 of 80). A third of the extracted items match one of those points. The others are mostly smaller decisions and tasks that a 200-word summary leaves out, such as "S0 will take the minutes". That share is therefore a floor on precision, not precision itself.

**The manual transcript did worse, not better.** AMI's transcript has no punctuation or capitals, and its disfluencies are kept. The model tidies the quotes it copies, so 37 of its 139 quotes could not be found and their items were dropped, against 16 of 134 on Whisper's punctuated text. The check that keeps invented items out also costs real ones when the transcript is messy.

**Two corrections to the evaluation.** Both were made after a first run, and both made it fairer, not the extractor better:

- Summary sections reading "\*NA\*" were first counted as points to find.
- Each summary point was first compared only with extracted items of the same kind. That missed cases such as "the remote will have an audio signal", which AMI lists as a decision and the model as an action.

**Every item shown quotes the transcript.** Of the 134 items the model proposed on the pipeline transcripts, 16 were dropped because their quote is not in the transcript.

## Running it

What you need:

- Windows or Linux;
- CMake and a C++ compiler; for the GPU, the CUDA toolkit and MSVC on Windows;
- Python 3.14 and Node 24.

```bash
scripts/fetch-deps.sh                        # whisper.cpp v1.9.5, Whisper large-v3-turbo, Silero VAD
cmake -S asr -B asr/build -DGGML_CUDA=ON && cmake --build asr/build --config Release --parallel
cd pipeline && python -m venv .venv && .venv/Scripts/pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
cd ../app && npm install && npm start        # the desktop app
```

Decisions and action items need llama.cpp's `llama-server` with Qwen2.5-7B-Instruct (Q4_K_M) on port 8095. Without it, the app still transcribes and separates speakers.

`minutes-asr` also works on its own:

```bash
asr/build/Release/minutes-asr file meeting.wav --model third_party/models/ggml-large-v3-turbo.bin --vad-model third_party/models/ggml-silero-v5.1.2.bin
asr/build/Release/minutes-asr live --model third_party/models/ggml-large-v3-turbo.bin --record meeting.wav   # "stop" on stdin ends it
```

### From an AI agent (Claude Code, Codex, Cursor)

An agent can't listen to a recording, but it can run Minutes on one and write the minutes itself.
The [Minutes skill on Agensi](https://agensi.io/skills/meeting-minutes-meeting-notes-summary-with-action-items) does
this in three steps. It also works from a transcript you already have (Zoom, Teams, Meet, Otter, VTT, SRT, Word),
with nothing to install except Python, and it checks owners and deadlines too:

1. **Transcript and speakers, without the local LLM:**

   ```bash
   cd pipeline && python -m minutes.process meeting.wav --no-llm      # writes meeting.minutes.json
   ```

   `minutes-asr` reads 16-bit or float WAV at any rate. Convert other formats first:
   `ffmpeg -i meeting.m4a -ac 1 -ar 16000 meeting.wav`.

2. **The agent reads the transcript** and lists decisions and action items, each with a quote
   copied from it, in `items.json`: `[{"type": "decision", "text": "...", "quote": "..."}]`.

3. **Every quote is checked against the transcript:**

   ```bash
   python -m minutes.check meeting.minutes.json items.json   # {"kept": [...], "dropped": [...]}
   ```

   The rule is the extractor's: case and punctuation ignored, 90% similar or more. A quote may
   also run over two or three consecutive lines, since speaker turns can cut a sentence. A kept
   item gains its speaker and its time in the recording, and an item whose quote isn't there is
   dropped.

On 6 minutes of AMI's ES2004d, saved at 48 kHz stereo, steps 1 and 3 took 26 s on an RTX 2060.
Four decisions were written from the transcript, plus one invented action. The check kept the
four, each with its speaker and time, and dropped the invented one.

The same test from a fresh clone, with the release's CPU `minutes-asr` and PyTorch without CUDA,
took 303 s, about 50 s per minute of audio. It kept and dropped the same items. Against AMI's
manual transcript of those 6 minutes, the CPU transcript has a 33.4% word error rate and the
GPU one 34.0%: the two differ, but neither is worse.

**The light install: no PyTorch, no GPU, no build.** Each
[release](https://github.com/YUStulinu/Minutes/releases) (Windows or Linux) holds `minutes-asr`
(CPU build) and `minutes/`, a few files that need only Python's standard library:

```bash
python -m minutes.lite transcribe meeting.wav [--model small] [--language en]   # writes meeting.minutes.json
python -m minutes.lite check meeting.minutes.json items.json                    # same rule as minutes.check
python -m minutes.lite docx meeting.minutes.md [meeting.docx]                   # the minutes as a Word document
python -m minutes.lite talktime meeting.minutes.json                         # how long each speaker spoke (needs speaker labels)
```

Run them from the unpacked folder. The first `transcribe` downloads the Whisper model you pick
(`tiny` 78 MB, `base` 148 MB, `small` 488 MB (the default), `medium` 1.5 GB, `large-v3-turbo`
1.6 GB) and Silero VAD into `models/`, each checked against its SHA-256. The language is detected
unless you give `--language`. What you give up:
- **Speakers.** The lines have no speaker labels; telling voices apart needs the full install.
- **Accuracy.** The AMI numbers above are for large-v3-turbo. The smaller models make more mistakes;
  how many more was not measured here.

On a 16-thread laptop CPU, 2 minutes of an AMI meeting (EN2002a) took 48 s with `small` and 22 s
with `base`, from the Windows release archive. The release workflow runs both commands from the archive, on a sample, before publishing.

To reproduce the evaluation:

```bash
scripts/fetch-deps.sh --ami && cd pipeline
python -m minutes.ami && python -m minutes.evaluate_asr validation --vad && python -m minutes.evaluate_asr test --vad
python -m minutes.evaluate_diarization validation --regions vad --method spectral && python -m minutes.evaluate_diarization test --regions vad --method spectral
for m in <test meetings>; do python -m minutes.process ../data/meetings/$m.wav --asr ../data/asr/vad/$m.jsonl --out ../data/minutes/$m.minutes.json --no-llm; done
python -m minutes.evaluate_actions
```

**Limits.**
- The models handle English. Whisper can transcribe other languages (`--language`), but the separation and extraction settings were only checked on English.
- Overlapping speech goes to one speaker at most.
- In the live view, speakers are only known after the meeting, when the recording is processed.
- Live recording starts once the model has loaded, about 3 seconds after pressing Record. The app says "Listening…" from that moment.

## Tests

| Part | Tests | What they cover |
|---|---|---|
| C++ | 5 | WAV reading, writing and resampling; cutting a live stream at pauses, ignoring blips and splitting monologues; JSON output |
| Python | 9 | speech regions and windows; clustering; speaker turns and word attribution; quote anchoring; checking items written elsewhere, including quotes across a speaker cut; audio at other rates resampled to 16 kHz; transcript chunking; AMI summary and RTTM readers |
| TypeScript | 5 | time formatting; speaker naming; talk time; Markdown export; finding the line at a playback time |

CI builds whisper.cpp and `minutes-asr` with GCC and MSVC, runs the tests, and transcribes whisper.cpp's JFK sample with the tiny English model, checking the famous sentence comes out.

## Licences

| What | Licence |
|---|---|
| Minutes | MIT |
| whisper.cpp, Whisper models, Silero VAD (ggml) | MIT |
| miniaudio | public domain / MIT-0 |
| SpeechBrain and its ECAPA model | Apache 2.0 |
| Qwen2.5-7B-Instruct | Apache 2.0 |
| AMI Meeting Corpus | CC BY 4.0. Not redistributed here: `scripts/fetch-deps.sh --ami` downloads the audio from the Hugging Face copy and the annotations from the Internet Archive's copy of the official file. |

---

[Commit history](https://github.com/YUStulinu/Minutes/commits/main/) · [Contributors](https://github.com/YUStulinu/Minutes/graphs/contributors)
