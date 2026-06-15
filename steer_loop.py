#! /usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "transformers>=5.0.0rc1",
#     "mlx-audio>=0.3.0",
#     "typer",
#     "numpy",
#     "soundfile",
#     "scipy",
#     "torch",
# ]
# ///
"""Interactive steering loop for cloned TTS experiments."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import soundfile as sf
import typer

MODULE_PATH = Path(__file__).resolve().parent / "compare_cloning_models.py"
spec = importlib.util.spec_from_file_location("compare_cloning_models", MODULE_PATH)
assert spec is not None
assert spec.loader is not None
compare = importlib.util.module_from_spec(spec)
sys.modules["compare_cloning_models"] = compare
spec.loader.exec_module(compare)


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def play_audio(audio, sample_rate: int) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_file:
        path = Path(temp_file.name)
        sf.write(str(path), np.array(audio), sample_rate)
        subprocess.run(["afplay", str(path)], check=True)


def save_audio(audio, sample_rate: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path = compare.get_unique_filename(path)
    sf.write(str(path), np.array(audio), sample_rate)
    return path


def prompt_for_text(text: str | None) -> str:
    if text is not None:
        return compare.resolve_text(text)

    eprint("Enter text to speak. Finish with Ctrl-D:")
    try:
        return compare.resolve_text(sys.stdin.read())
    except KeyboardInterrupt:
        raise typer.Abort()


def steering_help(model: str) -> str:
    if model == "higgs-v3":
        return (
            "Higgs: enter inline tokens, e.g. <|emotion:amusement|><|prosody:expressive_high|>\n"
            "Usable tokens: https://huggingface.co/bosonai/higgs-audio-v3-tts-4b#control-tokens"
        )
    if model == "fish":
        return "Fish: enter tag text, e.g. whisper, excited, low voice, angry, [sigh]"
    if model == "voxcpm2":
        return "VoxCPM2: enter free-form instruction, e.g. Speak slowly, warmly, with a deep voice."
    if model == "omnivoice":
        return "OmniVoice: limited tags only, e.g. [laughter], [sigh]"
    return "Enter steering instruction. Empty input uses no/ default steering. q quits."


def generate_once(
    *,
    spec: compare.ModelSpec,
    text: str,
    ref_audio: Path,
    ref_text: str | None,
    language: str,
    steering: str | None,
    verbose: bool,
):
    request = compare.GenerateRequest(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        instruct=steering,
        language=language,
        verbose=verbose,
    )
    return spec.generate(request)


def main(
    text: Annotated[
        str | None,
        typer.Argument(help="Text to speak repeatedly. If omitted, read from stdin."),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model alias to test."),
    ] = "voxcpm2",
    ref_audio: Annotated[
        str,
        typer.Option("--ref-audio", help="Reference WAV/audio file used for cloning."),
    ] = "martin.wav",
    ref_text: Annotated[
        str | None,
        typer.Option("--ref-text", help="Reference transcript for reference audio."),
    ] = None,
    ref_text_file: Annotated[
        str | None,
        typer.Option("--ref-text-file", help="File containing reference transcript."),
    ] = "martin.txt",
    language: Annotated[
        str,
        typer.Option("--language", "-l", help="Language for TTS."),
    ] = "German",
    output_dir: Annotated[
        str,
        typer.Option("--output-dir", help="Directory for saved loop outputs."),
    ] = "comparisons/steer-loop",
    save: Annotated[
        bool,
        typer.Option("--save", help="Also save every generated WAV."),
    ] = True,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Verbose generation logs."),
    ] = False,
):
    """Interactively try multiple voice steering instructions for one fixed text."""
    if model not in compare.MODEL_SPECS:
        aliases = ", ".join(sorted(compare.MODEL_SPECS))
        raise typer.BadParameter(f"Unknown model alias {model!r}. Available: {aliases}")

    ref_audio_path = Path(ref_audio)
    if not ref_audio_path.exists():
        raise typer.BadParameter(f"Reference audio file not found: {ref_audio}")

    spec = compare.MODEL_SPECS[model]
    resolved_ref_text = None
    if spec.needs_ref_text or ref_text is not None:
        resolved_ref_text = compare.resolve_ref_text(ref_text, ref_text_file)
    elif ref_text_file is not None and Path(ref_text_file).exists():
        resolved_ref_text = compare.resolve_ref_text(ref_text, ref_text_file)

    resolved_text = prompt_for_text(text)
    out_dir = Path(output_dir)

    eprint(f"Model: {model} ({spec.model_id})")
    eprint(f"Text: {resolved_text}")
    eprint(steering_help(model))
    eprint("Commands: q/quit/exit = stop, . = repeat previous steering")

    previous_steering: str | None = None
    counter = 1

    while True:
        try:
            raw = input("steering> ")
        except (EOFError, KeyboardInterrupt):
            eprint("\nbye")
            return

        command = raw.strip()
        if command.lower() in {"q", "quit", "exit"}:
            eprint("bye")
            return
        if command == ".":
            steering = previous_steering
        else:
            steering = command or None
            previous_steering = steering

        eprint(f"Generating #{counter} with steering: {steering or '<none>'}")
        try:
            generated = generate_once(
                spec=spec,
                text=resolved_text,
                ref_audio=ref_audio_path,
                ref_text=resolved_ref_text,
                language=language,
                steering=steering,
                verbose=verbose,
            )
        except Exception as exc:
            eprint(f"ERROR: {type(exc).__name__}: {exc}")
            continue

        if save:
            output = save_audio(
                generated.audio,
                generated.sample_rate,
                out_dir / f"{counter:03d}_{model}.wav",
            )
            eprint(f"Saved: {output}")

        try:
            play_audio(generated.audio, generated.sample_rate)
        except subprocess.CalledProcessError as exc:
            eprint(f"ERROR playing audio: {exc}")

        counter += 1


if __name__ == "__main__":
    app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
    app.command()(main)
    app()
