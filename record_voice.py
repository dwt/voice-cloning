#!/usr/bin/env python3
"""Record a short voice reference (macOS).

Storage contract in var/<speaker>/:
  reference-NNN.wav   Mono PCM WAV, 24 kHz, captured from the default microphone.
  reference-NNN.txt   UTF-8 transcript of exactly that recording, one line.
  reference-NNN.json  UTF-8 JSON metadata: {"language": "de"} (ISO language code).

Files with the same NNN form one reference. Existing numbers are never reused.
steer_loop.py --voice DIR selects the newest complete reference pair and reads its language.
Other clone scripts still accept a single WAV and TXT.
"""

import argparse
import json
import re
import signal
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from spectrogram import show_spectrogram


def transcribe(recording: Path) -> str:
    from mlx_audio.stt.utils import load

    model = load("mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit")
    return "".join(model.generate(str(recording), stream=True)).strip()


def edit_transcript(suggestion: str) -> str:
    if suggestion and sys.stdin.isatty():
        import readline

        readline.set_startup_hook(lambda: readline.insert_text(suggestion))
        try:
            return input("Correct transcript (Enter to accept): ").strip()
        finally:
            readline.set_startup_hook()
    response = input(f"Correct transcript [{suggestion}]: ").strip()
    return response or suggestion


def record_audio(recording: Path) -> None:
    print(
        "Recording from the default microphone; press Ctrl-C to stop ...",
        flush=True,
    )
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            ":default",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            str(recording),
        ],
        start_new_session=True,
    )
    try:
        try:
            status = process.wait()
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            process.wait()
            status = 0  # ffmpeg may return 255 when stopped by SIGINT.
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    if status != 0:
        raise ValueError(f"ffmpeg failed (exit status {status})")
    try:
        with wave.open(str(recording), "rb") as audio:
            if audio.getnframes() == 0:
                raise ValueError("No audio was recorded")
    except (FileNotFoundError, wave.Error) as exc:
        raise ValueError("No valid WAV was recorded") from exc


def get_transcript(recording: Path) -> str:
    try:
        print("Transcribing with MLX-Audio ...", flush=True)
        suggestion = transcribe(recording)
    except Exception as exc:  # noqa: BLE001 - MLX/model downloads can fail in many ways.
        print(
            f"Transcription unavailable ({exc}); enter text manually.",
            file=sys.stderr,
        )
        suggestion = ""
    transcript = edit_transcript(suggestion)
    if not transcript:
        raise ValueError("Transcript must not be empty; recording discarded")
    return transcript


def save_reference(
    directory: Path, recording: Path, transcript: str, language: str
) -> Path:
    number = 1
    while True:
        base = directory / f"reference-{number:03d}"
        wav, txt, metadata = (
            base.with_suffix(".wav"),
            base.with_suffix(".txt"),
            base.with_suffix(".json"),
        )
        if not any(path.exists() for path in (wav, txt, metadata)):
            break
        number += 1
    txt.write_text(transcript + "\n", encoding="utf-8")
    metadata.write_text(json.dumps({"language": language}) + "\n", encoding="utf-8")
    recording.replace(wav)
    print(f"Saved {wav}, {txt} and {metadata}")
    return wav


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speaker", help="Name of the speaker (letters, digits, _ or -)")

    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "var",
        help="Directory for speaker folders (default: var/ next to this script)",
    )
    parser.add_argument("--play", action="store_true", help="Play the saved recording.")
    parser.add_argument("--show", action="store_true", help="Show a captioned spectrogram via timg.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.speaker):
        parser.error("speaker must contain only letters, digits, _ or -")

    try:
        language = input("Language [de]: ").strip().lower() or "de"
        if not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError(
                "Language must be a two- or three-letter code (e.g. de, en)"
            )
        directory = args.output_root / args.speaker
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".recording-", dir=directory
        ) as temporary:
            recording = Path(temporary) / "reference.wav"
            record_audio(recording)
            transcript = get_transcript(recording)
            saved = save_reference(directory, recording, transcript, language)
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print(f"Recording not saved: {exc}", file=sys.stderr)
        return 1
    try:
        if args.show:
            show_spectrogram(saved, transcript)
        if args.play:
            subprocess.run(["afplay", str(saved)], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Recording saved, but output failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
