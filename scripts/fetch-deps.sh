#!/usr/bin/env bash
# Downloads what Minutes uses but does not keep in git, checking SHA-256 where the file is fixed:
#   - whisper.cpp v1.9.5 (MIT) into third_party/whisper.cpp, built with asr/;
#   - Whisper large-v3-turbo (MIT, 1.6 GB) and Silero VAD v5.1.2 (MIT) in ggml format;
#   - with --ami: the AMI Meeting Corpus test and validation meetings (CC BY 4.0): headset-mix audio
#     from the Hugging Face copy diarizers-community/ami, and the manual annotations 1.6.2 (words,
#     abstractive summaries). The annotations come from the Internet Archive's copy of the official
#     file, since groups.inf.ed.ac.uk refused downloads when this was written.
#   scripts/fetch-deps.sh [--ami]
set -euo pipefail
# Git Bash on some Windows images has no unzip; Windows' own tar.exe (bsdtar) reads zip files.
# shortcut: the fallback handles only "unzip -qo ZIP [-d DIR]", the only form used here.
command -v unzip >/dev/null 2>&1 || unzip() {
  local z="$2" d="${4:-.}"; mkdir -p "$d"
  "$SYSTEMROOT/System32/tar.exe" -xf "$(cygpath -w "$z")" -C "$(cygpath -w "$d")"
}
root="$(cd "$(dirname "$0")/.." && pwd)"
tp="$root/third_party"
mkdir -p "$tp/models"
ami=0
for a in "$@"; do
  case "$a" in
    --ami) ami=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

fetch() { # url sha256 file
  local url="$1" sha="$2" file="$3"
  if [ ! -f "$file" ] || ! echo "$sha  $file" | sha256sum -c - >/dev/null 2>&1; then
    echo "downloading $url"
    mkdir -p "$(dirname "$file")"
    curl -fsSL --retry 3 -o "$file.part" "$url" || { echo "download failed: $url" >&2; exit 1; }
    echo "$sha  $file.part" | sha256sum -c - >/dev/null || { echo "checksum mismatch: $url" >&2; rm -f "$file.part"; exit 1; }
    mv "$file.part" "$file"
  fi
}

hf="https://huggingface.co"
fetch "$hf/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin" \
  1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69 "$tp/models/ggml-large-v3-turbo.bin"
fetch "$hf/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v5.1.2.bin" \
  29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf "$tp/models/ggml-silero-v5.1.2.bin"

# whisper.cpp's source, for building minutes-asr (a release download of it needs none). The models
# come first, so they are there even if this fails. Some of its example paths pass Windows' 260
# characters in a deep folder: core.longpaths lets git write them.
[ -d "$tp/whisper.cpp/.git" ] || git -c core.longpaths=true clone -q https://github.com/ggml-org/whisper.cpp "$tp/whisper.cpp"
git -C "$tp/whisper.cpp" config core.longpaths true
git -C "$tp/whisper.cpp" checkout -q d1be6fde11ac6e0407606b4e42fe72d34add8037  # v1.9.5

if [ $ami = 1 ]; then
  raw="$root/data/raw"
  ds="$hf/datasets/diarizers-community/ami/resolve/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0/ihm"
  fetch "$ds/test-00000-of-00003.parquet" d0d57a08d591f0eb22a039e9c7da87715735b6fe13ff87f79268a5d9bd960b1a "$raw/ami-audio/test-0.parquet"
  fetch "$ds/test-00001-of-00003.parquet" da841e4a48cff9309aa6d90fceddd068c08462b4b01281c8390bf2b81bd9c623 "$raw/ami-audio/test-1.parquet"
  fetch "$ds/test-00002-of-00003.parquet" 378872b76071268eeaf732f9e3809e9cc2b4a2531c62231718092b626eed0a03 "$raw/ami-audio/test-2.parquet"
  fetch "$ds/validation-00000-of-00003.parquet" 28c1344d598c6dde0dc9ffc95b740f21c28a8aea1fe975357b2ffdb44d449ae1 "$raw/ami-audio/validation-0.parquet"
  fetch "$ds/validation-00001-of-00003.parquet" 3f7d3de6a42c486061543fafbe82fb9240a0366041c93d76e7bda5af63271f23 "$raw/ami-audio/validation-1.parquet"
  fetch "$ds/validation-00002-of-00003.parquet" 24acb093876ea1929b17261edd5bb8a4ad677ba83e9f203a6cfb8182d48cde2f "$raw/ami-audio/validation-2.parquet"
  fetch "http://web.archive.org/web/20200129130421id_/http://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip" \
    b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d "$raw/ami_public_manual_1.6.2.zip"
  [ -d "$raw/ami/words" ] || unzip -qo "$raw/ami_public_manual_1.6.2.zip" -d "$raw/ami"
fi
echo "done"
