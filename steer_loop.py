#!/usr/bin/env python3
"""Try model-specific steering repeatedly without reloading the TTS model."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import soundfile as sf
import typer


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    help: str
    needs_ref_text: bool = True


MODELS = {
    "voxcpm2": ModelSpec(
        "mlx-community/VoxCPM2-8bit",
        "VoxCPM2: free-form voice/delivery description, e.g. Speak slowly, warmly, with a deep voice.",
        needs_ref_text=False,
    ),
    "higgs-v3": ModelSpec(
        "bosonai/higgs-audio-v3-tts-4b",
        "Higgs v3: inline tokens, e.g. <|emotion:fear|><|prosody:expressive_high|>.\n"
        "See Higgs-Control-Tokens.md for the available tokens.",
    ),
    "fish-drama3": ModelSpec(
        "mlx-community/fish-audio-drama-3-4bit",
        "Fish Drama 3: delivery cue at the start, e.g. [whispers], [sighs], [laughs].\n"
        "The 4-bit checkpoint needs about 26 GB peak memory on an M3 Max.",
    ),
    "omnivoice": ModelSpec(
        "mlx-community/OmniVoice-bf16",
        "OmniVoice: limited nonverbal tags, e.g. [sigh], [laughter].\n"
        "Tags are documented, but their effect on German speech is not guaranteed.",
    ),
    "chatterbox": ModelSpec(
        "mlx-community/chatterbox-multilingual-v3",
        "Chatterbox multilingual v3: emotion exaggeration from 0 to 1, e.g. 0.1 or 0.9.",
        needs_ref_text=False,
    ),
    "ming3-dense": ModelSpec(
        "mlx-community/Ming-3.0-tts-0.5B-bf16",
        "Ming 3.0 Dense: free-form delivery instruction, e.g. Speak calmly and softly.\n"
        "For structured emotion/speed controls, use the model's ming3_instruction() API.",
    ),
    "reverb": ModelSpec(
        "nativ-community/Reverb-TTS-bf16",
        "Reverb: speaking speed multiplier > 0, e.g. 0.8 or 1.2. Weights: CC BY-NC 4.0.",
    ),
    "zonos3-mini": ModelSpec(
        "mlx-community/ZONOS3-Mini",
        "ZONOS3-Mini: speaking speed multiplier > 0, e.g. 0.8 or 1.2. No free-form emotion control in MLX.",
        needs_ref_text=False,
    ),
    "moss-v1.5": ModelSpec(
        "OpenMOSS-Team/MOSS-TTS-v1.5",
        "MOSS-TTS v1.5: inline pause at the start, e.g. [pause 1.2s]. No free-form emotion control.",
        needs_ref_text=False,
    ),
}


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def play_audio(audio, sample_rate: int) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav") as temp_file:
        sf.write(temp_file.name, np.asarray(audio), sample_rate)
        subprocess.run(["afplay", temp_file.name], check=True)


def save_audio(audio, sample_rate: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path
    index = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        index += 1
    sf.write(candidate, np.asarray(audio), sample_rate)
    return candidate


def resolve_voice(directory: Path) -> tuple[Path, str, str]:
    """Select the newest complete reference from record_voice.py's contract."""
    if not directory.is_dir():
        raise ValueError(f"Voice directory not found: {directory}")
    references = (
        wav
        for wav in directory.glob("reference-*.wav")
        if re.fullmatch(r"reference-\d{3,}\.wav", wav.name)
    )
    for wav in sorted(references, key=lambda path: int(path.stem[10:]), reverse=True):
        txt = wav.with_suffix(".txt")
        metadata = wav.with_suffix(".json")
        if not txt.is_file() or not metadata.is_file():
            continue
        try:
            language = json.loads(metadata.read_text(encoding="utf-8"))["language"]
            transcript = txt.read_text(encoding="utf-8").strip()
        except OSError, UnicodeError, ValueError, KeyError, TypeError:
            continue
        if isinstance(language, str) and language and transcript:
            return wav, transcript, language.lower()
    raise ValueError(f"No complete reference (WAV/TXT/JSON) in {directory}")


def steering_kwargs(
    spec: ModelSpec, text: str, steering: str | None, language: str = "de"
) -> dict:
    model_id = spec.model_id
    kwargs = {"text": text}
    if "VoxCPM2" in model_id:
        kwargs["instruct"] = steering
    elif "higgs-audio-v3" in model_id:
        if steering:
            if not steering.startswith("<|"):
                raise ValueError(
                    "Higgs steering must start with a <|...|> control token"
                )
            kwargs["text"] = steering + text
    elif "fish-audio-drama-3" in model_id:
        if steering:
            tag = steering if steering.startswith("[") else f"[{steering}]"
            kwargs["text"] = f"{tag} {text}"
    elif "OmniVoice" in model_id:
        kwargs["language"] = language
        kwargs["duration_s"] = 10.0
        if steering:
            if not steering.startswith("[") or not steering.endswith("]"):
                raise ValueError("OmniVoice expects a tag such as [sigh]")
            kwargs["text"] = f"{steering} {text}"
    elif "chatterbox" in model_id:
        kwargs["lang_code"] = "de"
        value = float(steering) if steering else 0.1
        if not 0 <= value <= 1:
            raise ValueError("Chatterbox exaggeration must be between 0 and 1")
        kwargs["exaggeration"] = value
    elif "Ming-3.0" in model_id:
        kwargs.update(lang_code="de", instruct=steering)
    elif "Reverb" in model_id or "ZONOS3" in model_id:
        kwargs["lang_code"] = "de"
        value = float(steering) if steering else 1.0
        if not 0 < value < float("inf"):
            raise ValueError("Speed must be a finite number greater than 0")
        kwargs["speed"] = value
    elif "MOSS-TTS-v1.5" in model_id:
        kwargs["language"] = "German"
        if steering:
            if not re.fullmatch(r"\[pause (?:\d+(?:\.\d+)?|\.\d+)s\]", steering):
                raise ValueError("MOSS expects a pause such as [pause 1.2s]")
            kwargs["text"] = f"{steering} {text}"
    return kwargs


def generate_once(
    model,
    spec: ModelSpec,
    text: str,
    ref_audio: Path,
    ref_text: str | None,
    steering: str | None,
):
    kwargs = steering_kwargs(spec, text, steering)
    kwargs["ref_audio"] = str(ref_audio)
    if spec.needs_ref_text:
        kwargs["ref_text"] = ref_text
    results = list(model.generate(**kwargs))
    if not results:
        raise ValueError("Model generated no audio")
    sample_rate = results[0].sample_rate
    if any(result.sample_rate != sample_rate for result in results):
        raise ValueError("Model returned chunks with different sample rates")
    audio = np.concatenate([np.asarray(result.audio) for result in results])
    return audio, sample_rate


def steering_loop(
    model,
    spec: ModelSpec,
    text: str,
    ref_audio: Path,
    ref_text: str | None,
    *,
    save: bool = True,
    output_dir: Path = Path("comparisons/steer-loop"),
) -> None:
    previous: str | None = None
    counter = 1
    while True:
        eprint(spec.help)
        eprint("Enter = default steering, . = repeat previous, q = quit")
        try:
            command = input("steering> ").strip()
        except EOFError, KeyboardInterrupt:
            eprint("\nbye")
            return
        if command.lower() in {"q", "quit", "exit"}:
            return
        steering = previous if command == "." else command or None
        if command != ".":
            previous = steering
        try:
            audio, sample_rate = generate_once(
                model, spec, text, ref_audio, ref_text, steering
            )
        except Exception as exc:  # noqa: BLE001 - keep the interactive session alive after model errors
            eprint(f"ERROR generating audio: {type(exc).__name__}: {exc}")
            continue
        if save:
            path = save_audio(audio, sample_rate, output_dir / f"{counter:03d}.wav")
            eprint(f"Saved: {path}")
        try:
            play_audio(audio, sample_rate)
        except (OSError, subprocess.CalledProcessError) as exc:
            eprint(f"ERROR playing audio: {exc}")
        counter += 1


def main(
    text: Annotated[
        str | None,
        typer.Argument(help="Fixed German text to speak; otherwise read from stdin."),
    ] = None,
    model: Annotated[
        str, typer.Option("--model", "-m", help="Steering model alias.")
    ] = "voxcpm2",
    voice: Annotated[
        Path | None,
        typer.Option(
            "--voice",
            help="Directory of reference WAV/TXT/JSON pairs from record_voice.py.",
        ),
    ] = None,
    ref_audio: Annotated[
        Path | None, typer.Option("--ref-audio", help="Reference recording to clone.")
    ] = None,
    ref_text: Annotated[
        str | None, typer.Option("--ref-text", help="Exact reference transcript.")
    ] = None,
    ref_text_file: Annotated[
        Path | None, typer.Option("--ref-text-file", help="Transcript file.")
    ] = None,
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory for saved takes.")
    ] = Path("comparisons/steer-loop"),
    save: Annotated[
        bool,
        typer.Option(
            "--save/--no-save", help="Save each take as a WAV; always play it."
        ),
    ] = True,
) -> None:
    """Experiment with a cloned German voice and model-specific steering."""
    if model not in MODELS:
        raise typer.BadParameter(
            f"Unknown model {model!r}. Available: {', '.join(MODELS)}"
        )
    if voice is not None:
        if ref_audio is not None or ref_text is not None or ref_text_file is not None:
            raise typer.BadParameter(
                "--voice cannot be combined with --ref-audio, --ref-text or --ref-text-file"
            )
        try:
            ref_audio, ref_text = resolve_voice(voice)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        eprint(f"Voice reference: {ref_audio}")
    else:
        ref_audio = ref_audio or Path("martin.wav")
        ref_text_file = ref_text_file or Path("martin.txt")
    if not ref_audio.is_file():
        raise typer.BadParameter(f"Reference audio not found: {ref_audio}")
    spec = MODELS[model]
    if spec.needs_ref_text:
        if ref_text is None:
            if not ref_text_file.is_file():
                raise typer.BadParameter(
                    f"Reference transcript not found: {ref_text_file}"
                )
            ref_text = ref_text_file.read_text(encoding="utf-8").strip()
        if not ref_text or not ref_text.strip():
            raise typer.BadParameter("Reference transcript must not be empty")

    spoken_text = (text if text is not None else sys.stdin.read()).strip()
    if not spoken_text:
        raise typer.BadParameter("Text must not be empty")

    from mlx_audio.tts.utils import load_model

    eprint(f"Loading {model}: {spec.model_id}")
    loaded_model = load_model(spec.model_id)
    eprint(f"Text: {spoken_text}")
    steering_loop(
        loaded_model,
        spec,
        spoken_text,
        ref_audio,
        ref_text,
        save=save,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    typer.run(main)
