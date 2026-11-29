#!/usr/bin/env python3
"""Try model-specific steering repeatedly without reloading the TTS model."""

from __future__ import annotations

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

from spectrogram import show_spectrogram
from voice_reference import resolve_voice


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    help: str
    needs_ref_text: bool = True
    example_steering: str | None = None


HIGGS_DEFAULT_TEXT = (
    "<|prosody:expressive_high|>Aussprache <|prosody:pause|> "
    "<|sfx:cough|>ahem, mit verschiedenen prosodien."
)
FISH_DRAMA_DEFAULT_TEXT = "[whispers] Hallo, das ist ein Test meiner geklonten Stimme."


MODELS = {
    "voxcpm2": ModelSpec(
        "mlx-community/VoxCPM2-8bit",
        "VoxCPM2: free-form voice/delivery description, e.g. Speak slowly, warmly, with a deep voice.",
        needs_ref_text=False,
        example_steering="Speak warmly, with restrained excitement.",
    ),
    "higgs-v3": ModelSpec(
        "bosonai/higgs-audio-v3-tts-4b",
        "Higgs v3: edit the whole text with inline tokens, e.g. <|emotion:fear|><|prosody:expressive_high|>.\n"
        "See Higgs-Control-Tokens.md for the available tokens.",
    ),
    "fish-drama3": ModelSpec(
        "mlx-community/fish-audio-drama-3-4bit",
        "Fish Drama 3: delivery cue at the start, e.g. [whispers], [sighs], [laughs].\n"
        "The 4-bit checkpoint needs about 26 GB peak memory on an M3 Max.",
        example_steering="[whispers]",
    ),
    "omnivoice": ModelSpec(
        "mlx-community/OmniVoice-bf16",
        "OmniVoice: limited nonverbal tags, e.g. [sigh], [laughter].\n"
        "Tags are documented, but their effect on German speech is not guaranteed.",
        example_steering="[sigh]",
    ),
    "chatterbox": ModelSpec(
        "mlx-community/chatterbox-multilingual-v3",
        "Chatterbox multilingual v3: emotion exaggeration from 0 to 1, e.g. 0.1 or 0.9.",
        needs_ref_text=False,
        example_steering="0.7",
    ),
    "ming3-dense": ModelSpec(
        "mlx-community/Ming-3.0-tts-0.5B-bf16",
        "Ming 3.0 Dense: free-form delivery instruction, e.g. Speak calmly and softly.\n"
        "For structured emotion/speed controls, use the model's ming3_instruction() API.",
        example_steering="Speak slowly and warmly.",
    ),
    "reverb": ModelSpec(
        "nativ-community/Reverb-TTS-bf16",
        "Reverb: speaking speed multiplier > 0, e.g. 0.8 or 1.2. Weights: CC BY-NC 4.0.",
        example_steering="0.85",
    ),
    "zonos3-mini": ModelSpec(
        "mlx-community/ZONOS3-Mini",
        "ZONOS3-Mini: speaking speed multiplier > 0, e.g. 0.8 or 1.2. No free-form emotion control in MLX.",
        needs_ref_text=False,
        example_steering="0.85",
    ),
    "moss-v1.5": ModelSpec(
        "OpenMOSS-Team/MOSS-TTS-v1.5",
        "MOSS-TTS v1.5: inline pause at the start, e.g. [pause 1.2s]. No free-form emotion control.",
        needs_ref_text=False,
        example_steering="[pause 1.2s]",
    ),
}


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def select_model() -> str:
    choices = "".join(f"{alias}\t{spec.model_id}\n" for alias, spec in MODELS.items())
    try:
        result = subprocess.run(
            ["fzf", "--prompt=Model> "],
            input=choices,
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise typer.BadParameter("fzf is required without --model") from exc
    if result.returncode != 0 or not result.stdout.strip():
        eprint("No model selected")
        raise typer.Exit(1)
    alias = result.stdout.strip().split("\t", 1)[0]
    if alias not in MODELS:
        raise typer.BadParameter(f"Unknown model selected: {alias}")
    return alias


def select_voice(root: Path = Path("var")) -> Path:
    speakers = {}
    if root.is_dir():
        for directory in root.iterdir():
            if directory.is_dir():
                try:
                    resolve_voice(directory)
                except ValueError:
                    continue
                speakers[directory.name] = directory
    if not speakers:
        raise typer.BadParameter(
            f"No complete voice references in {root}/; use --voice or --ref-audio"
        )
    try:
        result = subprocess.run(
            ["fzf", "--prompt=Voice> "],
            input="".join(f"{name}\n" for name in sorted(speakers)),
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise typer.BadParameter(
            "fzf is required without --voice or --ref-audio"
        ) from exc
    if result.returncode != 0 or not result.stdout.strip():
        eprint("No voice selected")
        raise typer.Exit(1)
    name = result.stdout.strip()
    if name not in speakers:
        raise typer.BadParameter(f"Unknown voice selected: {name}")
    return speakers[name]


def resolve_spoken_text(text: str | None, default: str | None = None) -> str:
    if text is None:
        try:
            if sys.stdin.isatty():
                text = edit_prompt("Text to speak: ", default)
            else:
                text = sys.stdin.read()
        except EOFError as exc:
            raise typer.BadParameter("Text must not be empty") from exc
    text = text.strip()
    if not text:
        raise typer.BadParameter("Text must not be empty")
    return text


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
        kwargs["lang_code"] = language
        value = float(steering) if steering else 0.1
        if not 0 <= value <= 1:
            raise ValueError("Chatterbox exaggeration must be between 0 and 1")
        kwargs["exaggeration"] = value
    elif "Ming-3.0" in model_id:
        kwargs.update(lang_code=language, instruct=steering)
    elif "Reverb" in model_id or "ZONOS3" in model_id:
        kwargs["lang_code"] = language
        value = float(steering) if steering else 1.0
        if not 0 < value < float("inf"):
            raise ValueError("Speed must be a finite number greater than 0")
        kwargs["speed"] = value
    elif "MOSS-TTS-v1.5" in model_id:
        kwargs["language"] = {"de": "German", "en": "English"}[language]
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
    language: str = "de",
):
    kwargs = steering_kwargs(spec, text, steering, language)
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


def edit_prompt(prompt: str, default: str | None) -> str:
    if default is None:
        return input(prompt).strip()
    if sys.stdin.isatty():
        import readline

        readline.set_startup_hook(lambda: readline.insert_text(default))
        try:
            return input(prompt).strip() or default
        finally:
            readline.set_startup_hook()
    return input(f"{prompt}[{default}]: ").strip() or default


def edit_higgs_text(text: str) -> str:
    return edit_prompt("higgs text> ", text)


def steering_loop(
    model,
    spec: ModelSpec,
    text: str,
    ref_audio: Path,
    ref_text: str | None,
    *,
    language: str = "de",
    save: bool = True,
    output_dir: Path = Path("comparisons/steer-loop"),
    play: bool = True,
    show: bool = False,
) -> None:
    previous = spec.example_steering
    counter = 1
    higgs = "higgs-audio-v3" in spec.model_id
    fish_drama = "fish-audio-drama-3" in spec.model_id
    inline_text = higgs or fish_drama
    while True:
        eprint(spec.help)
        if inline_text:
            eprint("Edit the whole text; Enter = repeat, Ctrl-C = quit")
        else:
            eprint("Enter = suggested steering, . = repeat previous, Ctrl-C = quit")
        try:
            if higgs:
                command = edit_higgs_text(text)
            elif fish_drama:
                command = edit_prompt("fish-drama3 text> ", text)
            else:
                command = edit_prompt("steering> ", previous)
        except EOFError, KeyboardInterrupt:
            eprint("\nbye")
            return
        if command.lower() in {"q", "quit", "exit"}:
            return
        if inline_text:
            text = command
            steering = None
        else:
            steering = previous if command == "." else command or None
            if command != ".":
                previous = steering
        try:
            audio, sample_rate = generate_once(
                model, spec, text, ref_audio, ref_text, steering, language
            )
        except Exception as exc:  # noqa: BLE001 - keep the interactive session alive after model errors
            eprint(f"ERROR generating audio: {type(exc).__name__}: {exc}")
            continue
        if save:
            path = save_audio(audio, sample_rate, output_dir / f"{counter:03d}.wav")
            eprint(f"Saved: {path}")
        if show:
            try:
                if save:
                    show_spectrogram(path, text)
                else:
                    with tempfile.NamedTemporaryFile(suffix=".wav") as temporary:
                        sf.write(temporary.name, np.asarray(audio), sample_rate)
                        show_spectrogram(Path(temporary.name), text)
            except (OSError, subprocess.CalledProcessError) as exc:
                eprint(f"ERROR showing spectrogram: {exc}")
        if play:
            try:
                play_audio(audio, sample_rate)
            except (OSError, subprocess.CalledProcessError) as exc:
                eprint(f"ERROR playing audio: {exc}")
        counter += 1


def main(
    text: Annotated[
        str | None,
        typer.Argument(
            help="Text to speak; otherwise prompt in a terminal or read from stdin."
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model", "-m", help="Steering model alias; otherwise select with fzf."
        ),
    ] = None,
    list_models: Annotated[
        bool, typer.Option("--list-models", help="List supported models and exit.")
    ] = False,
    voice: Annotated[
        Path | None,
        typer.Option(
            "--voice",
            help="Speaker directory; otherwise select a speaker from var/ with fzf.",
        ),
    ] = None,
    ref_audio: Annotated[
        Path | None,
        typer.Option("--ref-audio", help="Custom reference recording; no default."),
    ] = None,
    ref_text: Annotated[
        str | None,
        typer.Option("--ref-text", help="Exact transcript for custom reference."),
    ] = None,
    ref_text_file: Annotated[
        Path | None,
        typer.Option("--ref-text-file", help="Transcript file for custom reference."),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option(
            "--language",
            help="Output language (de/en; default: voice language or de for custom audio).",
        ),
    ] = None,
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory for saved takes.")
    ] = Path("comparisons/steer-loop"),
    save: Annotated[
        bool,
        typer.Option("--save/--no-save", help="Save each take as a WAV."),
    ] = True,
    play: Annotated[
        bool, typer.Option("--play", help="Play audio (also with --show).")
    ] = False,
    show: Annotated[
        bool, typer.Option("--show", help="Show captioned spectrograms via timg.")
    ] = False,
) -> None:
    """Experiment with a cloned voice and model-specific steering.

    Without --voice or custom reference options, select a speaker from var/ with fzf.
    Audio, transcript and language come from the selected speaker directory.
    Do not combine --voice with --ref-audio, --ref-text or --ref-text-file.
    --language overrides the output language, not the language stored with the voice.
    Use --ref-audio with --ref-text or --ref-text-file for a custom reference.
    """
    if list_models:
        for alias, spec in MODELS.items():
            print(f"{alias}\t{spec.model_id}")
        return
    if model is not None and model not in MODELS:
        raise typer.BadParameter(
            f"Unknown model {model!r}. Available: {', '.join(MODELS)}"
        )
    explicit_reference = any(
        value is not None for value in (ref_audio, ref_text, ref_text_file)
    )
    if voice is not None and explicit_reference:
        raise typer.BadParameter(
            "--voice cannot be combined with --ref-audio, --ref-text or --ref-text-file"
        )
    if voice is not None or not explicit_reference:
        try:
            ref_audio, ref_text, reference_language = resolve_voice(
                voice if voice is not None else select_voice()
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        eprint(f"Voice reference: {ref_audio} ({reference_language})")
        language = language or reference_language
    else:
        if ref_audio is None:
            raise typer.BadParameter("--ref-audio is required for a custom reference")
        language = language or "de"
    if language not in {"de", "en"}:
        raise typer.BadParameter(f"Unsupported language {language!r}; use de or en")
    if not ref_audio.is_file():
        raise typer.BadParameter(f"Reference audio not found: {ref_audio}")
    if model is None:
        model = select_model()
    spec = MODELS[model]
    eprint(f"Selected model: {model} ({spec.model_id})")
    if spec.needs_ref_text:
        if ref_text is None:
            if ref_text_file is None or not ref_text_file.is_file():
                raise typer.BadParameter(
                    f"Reference transcript not found: {ref_text_file}"
                )
            ref_text = ref_text_file.read_text(encoding="utf-8").strip()
        if not ref_text or not ref_text.strip():
            raise typer.BadParameter("Reference transcript must not be empty")

    default_text = {
        "higgs-v3": HIGGS_DEFAULT_TEXT,
        "fish-drama3": FISH_DRAMA_DEFAULT_TEXT,
    }.get(model)
    spoken_text = resolve_spoken_text(text, default=default_text)

    from mlx_audio.tts.utils import load_model

    eprint(f"Language: {language}")
    eprint(f"Loading {model}: {spec.model_id}")
    loaded_model = load_model(spec.model_id)
    eprint(f"Text: {spoken_text}")
    steering_loop(
        loaded_model,
        spec,
        spoken_text,
        ref_audio,
        ref_text,
        language=language,
        save=save,
        output_dir=output_dir,
        play=play or not show,
        show=show,
    )


if __name__ == "__main__":
    typer.run(main)
