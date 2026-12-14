#!/usr/bin/env bash
# Downloads the on-device speech models (all from the sherpa-onnx GitHub releases).
#   silero_vad.onnx                                   ~0.6 MB  VAD
#   sherpa-onnx-streaming-zipformer-en-2023-06-26     ~320 MB  streaming ASR (int8 files used)
#   vits-piper-en_US-amy-low                          ~70 MB   TTS voice
set -euo pipefail
DIR="${RTMM_MODELS_DIR:-$(cd "$(dirname "$0")/.." && pwd)/models}"
B=https://github.com/k2-fsa/sherpa-onnx/releases/download
mkdir -p "$DIR" && cd "$DIR"
# completion markers are checked (not just the folder), so an interrupted download is redone
if [ ! -s silero_vad.onnx ] || [ "$(wc -c < silero_vad.onnx)" -lt 100000 ]; then
  curl -fsSL --retry 3 -o silero_vad.onnx.part "$B/asr-models/silero_vad.onnx" && mv silero_vad.onnx.part silero_vad.onnx
fi
fetch() {  # fetch <release-dir> <name>: download + extract, then mark complete
  [ -f "$2/.complete" ] && return 0
  rm -rf "$2"
  curl -fsSL --retry 3 "$B/$1/$2.tar.bz2" | tar xj
  touch "$2/.complete"
}
fetch asr-models sherpa-onnx-streaming-zipformer-en-2023-06-26
fetch tts-models vits-piper-en_US-amy-low
# keep only what is loaded at runtime
A=sherpa-onnx-streaming-zipformer-en-2023-06-26
rm -f $A/encoder-epoch-99-avg-1-chunk-16-left-128.onnx $A/joiner-epoch-99-avg-1-chunk-16-left-128.onnx \
      $A/decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx
rm -rf sherpa-onnx-streaming-zipformer-en-2023-06-26/test_wavs
echo "models ready in $DIR"; du -sh "$DIR"
