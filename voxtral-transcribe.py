#!/usr/bin/env python3
#
# Get current mlx-audio commit
# git ls-remote https://github.com/Blaizzy/mlx-audio.git refs/heads/main | awk '{print $1}'

import sys

from mlx_audio.stt.utils import load


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: voxtral-transcribe.py <path-to-audio.wav>")
        raise SystemExit(1)

    audio_path = sys.argv[1]
    try:
        # model = load("mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16")
        model = load("mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit")
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Tip: try transformers 4.x or a different mlx-community STT model.")
        raise

    # Streaming transcription
    for chunk in model.generate(audio_path, stream=True):
        print(chunk, end="", flush=True)


if __name__ == "__main__":
    main()
