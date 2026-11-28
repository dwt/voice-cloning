#!/usr/bin/env python3
"""Compare voice-cloning + steering TTS models supported by mlx-audio."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
import typer
from scipy.signal import resample_poly

from voice_reference import resolve_voice

try:
    import mlx.core as mx
except Exception:  # mlx might not be importable until script deps are installed
    mx = None


DEFAULT_INSTRUCT = (
    "Speak calmly, warmly, with a natural conversational rhythm and a slight smile."
)

QWEN3_CLONE_MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"


@dataclass(frozen=True)
class GenerateRequest:
    text: str
    ref_audio: Path
    ref_text: str | None
    instruct: str | None
    language: str
    verbose: bool


@dataclass(frozen=True)
class GeneratedAudio:
    audio: object
    sample_rate: int
    model_alias: str
    model_id: str


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    generate: Callable[[GenerateRequest], GeneratedAudio]
    needs_ref_text: bool = False
    steering_mode: Literal["instruct", "inline", "limited_inline", "none"] = "instruct"


@dataclass(frozen=True)
class RunResult:
    alias: str
    model_id: str
    status: Literal["ok", "error"]
    output: str | None
    sample_rate: int | None
    duration_seconds: float
    error: str | None = None


def eprint(*args, **kwargs) -> None:
    """Print to stderr (all user-facing output should go to stderr)."""
    print(*args, file=sys.stderr, **kwargs)


def get_unique_filename(base_path: Path) -> Path:
    """Return a unique filename, adding -2, -3, etc. if it already exists."""
    if not base_path.exists():
        return base_path

    stem = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent

    counter = 2
    while True:
        new_path = parent / f"{stem}-{counter}{suffix}"
        if not new_path.exists():
            return new_path
        counter += 1


def resolve_text(text: str | None) -> str:
    if text is None:
        if sys.stdin.isatty():
            raise typer.BadParameter(
                "No text provided. Pass text as an argument or pipe it via stdin."
            )
        try:
            text = sys.stdin.read().strip()
        except KeyboardInterrupt:
            raise typer.Abort()

    text = (text or "").strip()
    if not text:
        raise typer.BadParameter("Text cannot be empty.")
    return text


def resolve_ref_text(ref_text: str | None, ref_text_file: str | None) -> str:
    if ref_text is not None and ref_text_file is not None:
        raise typer.BadParameter(
            "--ref-text and --ref-text-file cannot be used together"
        )

    if ref_text is not None:
        ref_text = (ref_text or "").strip()
        if not ref_text:
            raise typer.BadParameter("Reference text cannot be empty.")
        return ref_text

    if ref_text_file is None:
        raise typer.BadParameter(
            "Missing reference text. Provide --ref-text or --ref-text-file."
        )

    try:
        ref_text = Path(ref_text_file).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise typer.BadParameter(f"Reference text file not found: {ref_text_file}")
    if not ref_text:
        raise typer.BadParameter("Reference text file is empty.")
    return ref_text


def require_ref_text(request: GenerateRequest, alias: str) -> str:
    if request.ref_text is None:
        raise typer.BadParameter(
            f"Model {alias!r} requires --ref-text or --ref-text-file"
        )
    return request.ref_text


def load_model(model_id: str):
    from mlx_audio.tts.utils import load_model as mlx_load_model

    return mlx_load_model(model_id)


def first_audio_result(results: Generator | list, alias: str):
    result_list = list(results)
    if not result_list:
        raise typer.ClickException(f"{alias}: audio generation failed - no results")
    return result_list[0]


def model_sample_rate(model, fallback: int | None = None) -> int:
    sample_rate = getattr(model, "sample_rate", None) or fallback
    if sample_rate is None:
        raise typer.ClickException("Model did not expose a sample rate")
    return int(sample_rate)


def language_code(language: str) -> str:
    normalized = language.strip().lower()
    return {
        "english": "en",
        "en": "en",
        "german": "de",
        "deutsch": "de",
        "de": "de",
        "chinese": "zh",
        "zh": "zh",
    }.get(normalized, normalized or "en")


def ref_audio_as_mx(model, ref_audio: Path, verbose: bool, label: str):
    """Load reference audio as mono MLX array at the model sample rate when known."""
    if mx is None:
        raise typer.ClickException(
            f"MLX is not available (failed to import mlx.core). Cannot run {label}."
        )

    try:
        ref_waveform, ref_sr = sf.read(str(ref_audio), always_2d=False)
    except FileNotFoundError:
        raise typer.BadParameter(f"Reference audio file not found: {ref_audio}")

    ref_waveform = np.asarray(ref_waveform, dtype=np.float32)
    if ref_waveform.ndim > 1:
        ref_waveform = ref_waveform.mean(axis=1)

    target_sr = getattr(model, "sample_rate", None)
    if target_sr is not None and ref_sr != target_sr:
        if verbose:
            eprint(f"{label}: resampling reference {ref_sr} Hz -> {target_sr} Hz")
        g = np.gcd(int(ref_sr), int(target_sr))
        ref_waveform = resample_poly(
            ref_waveform,
            up=int(target_sr // g),
            down=int(ref_sr // g),
        ).astype(np.float32, copy=False)

    return mx.array(ref_waveform)


def qwen_ref_audio_as_mx(model, ref_audio: Path, verbose: bool):
    """Qwen3 clone path expects an MLX array at the model sample rate."""
    return ref_audio_as_mx(model, ref_audio, verbose, "Qwen3 baseline")


def prefix_fish_text(text: str, instruct: str | None) -> str:
    if not instruct:
        return text
    stripped = instruct.strip()
    if stripped.startswith("[") or stripped.startswith("<|"):
        return f"{stripped} {text}"
    return f"[{stripped}] {text}"


def prefix_higgs_text(text: str, instruct: str | None) -> str:
    if not instruct:
        return text
    stripped = instruct.strip()
    if stripped.startswith("<|"):
        return f"{stripped}{text}"

    presets = {
        "happy": "<|emotion:happiness|><|prosody:expressive_high|>",
        "amused": "<|emotion:amusement|><|prosody:expressive_high|>",
        "excited": "<|emotion:excitement|><|prosody:expressive_high|>",
        "sad": "<|emotion:sadness|><|prosody:low|>",
    }
    prefix = presets.get(stripped.lower())
    if prefix is None:
        # Conservative default: do not invent undocumented tags from free text.
        return text
    return f"{prefix}{text}"


def prefix_omnivoice_text(text: str, instruct: str | None) -> str:
    if not instruct:
        return text
    stripped = instruct.strip()
    if stripped.startswith("["):
        return f"{stripped} {text}"
    return text


def generate_voxcpm2(request: GenerateRequest) -> GeneratedAudio:
    alias = "voxcpm2"
    model_id = "mlx-community/VoxCPM2-8bit"
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    result = first_audio_result(
        model.generate(
            text=request.text,
            ref_audio=str(request.ref_audio),
            instruct=request.instruct or DEFAULT_INSTRUCT,
            warmup_patches=1,
        ),
        alias,
    )
    return GeneratedAudio(
        result.audio, model_sample_rate(model, 48000), alias, model_id
    )


def generate_ming_dense(request: GenerateRequest) -> GeneratedAudio:
    alias = "ming-dense"
    model_id = "mlx-community/Ming-omni-tts-0.5B-bf16"
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    result = first_audio_result(
        model.generate(
            prompt="Please generate speech based on the following description.\n",
            text=request.text,
            ref_audio=str(request.ref_audio),
            ref_text=request.ref_text,
            instruct=request.instruct or DEFAULT_INSTRUCT,
            cfg_scale=2.0,
            sigma=0.25,
            temperature=0.0,
            max_tokens=200,
            lang_code=language_code(request.language),
        ),
        alias,
    )
    return GeneratedAudio(result.audio, model_sample_rate(model), alias, model_id)


def generate_ming(request: GenerateRequest) -> GeneratedAudio:
    alias = "ming"
    model_id = "mlx-community/Ming-omni-tts-16.8B-A3B-bf16"
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    result = first_audio_result(
        model.generate(
            prompt="Please generate speech based on the following description.\n",
            text=request.text,
            ref_audio=str(request.ref_audio),
            ref_text=request.ref_text,
            instruct=request.instruct or DEFAULT_INSTRUCT,
            cfg_scale=2.0,
            sigma=0.25,
            temperature=0.0,
            max_tokens=200,
            lang_code=language_code(request.language),
        ),
        alias,
    )
    return GeneratedAudio(result.audio, model_sample_rate(model), alias, model_id)


def generate_fish(request: GenerateRequest) -> GeneratedAudio:
    alias = "fish"
    model_id = "mlx-community/fish-audio-s2-pro"
    ref_text = require_ref_text(request, alias)
    text = prefix_fish_text(request.text, request.instruct)
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    ref_audio = ref_audio_as_mx(model, request.ref_audio, request.verbose, alias)
    result = first_audio_result(
        model.generate(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
        ),
        alias,
    )
    return GeneratedAudio(result.audio, model_sample_rate(model), alias, model_id)


def generate_higgs_v3(request: GenerateRequest) -> GeneratedAudio:
    alias = "higgs-v3"
    model_id = "bosonai/higgs-audio-v3-tts-4b"
    ref_text = require_ref_text(request, alias)
    text = prefix_higgs_text(request.text, request.instruct)
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    result = first_audio_result(
        model.generate(
            text=text,
            ref_audio=str(request.ref_audio),
            ref_text=ref_text,
            temperature=1.0,
            max_new_tokens=2048,
        ),
        alias,
    )
    return GeneratedAudio(result.audio, model_sample_rate(model), alias, model_id)


def generate_omnivoice(request: GenerateRequest) -> GeneratedAudio:
    alias = "omnivoice"
    model_id = "mlx-community/OmniVoice-bf16"
    ref_text = require_ref_text(request, alias)
    text = prefix_omnivoice_text(request.text, request.instruct)
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    result = first_audio_result(
        model.generate(
            text=text,
            language=language_code(request.language),
            ref_audio=str(request.ref_audio),
            ref_text=ref_text,
        ),
        alias,
    )
    return GeneratedAudio(
        result.audio, model_sample_rate(model, 24000), alias, model_id
    )


def generate_qwen3_clone_baseline(request: GenerateRequest) -> GeneratedAudio:
    alias = "qwen3-clone-baseline"
    model_id = QWEN3_CLONE_MODEL_ID
    ref_text = require_ref_text(request, alias)
    if request.verbose:
        eprint(f"{alias}: loading {model_id}")
    model = load_model(model_id)
    ref_audio = qwen_ref_audio_as_mx(model, request.ref_audio, request.verbose)
    result = first_audio_result(
        model.generate(
            text=request.text,
            ref_audio=ref_audio,
            ref_text=ref_text,
        ),
        alias,
    )
    return GeneratedAudio(result.audio, model_sample_rate(model), alias, model_id)


MODEL_SPECS: dict[str, ModelSpec] = {
    "voxcpm2": ModelSpec(
        alias="voxcpm2",
        model_id="mlx-community/VoxCPM2-8bit",
        generate=generate_voxcpm2,
        steering_mode="instruct",
    ),
    "fish": ModelSpec(
        alias="fish",
        model_id="mlx-community/fish-audio-s2-pro",
        generate=generate_fish,
        needs_ref_text=True,
        steering_mode="inline",
    ),
    "higgs-v3": ModelSpec(
        alias="higgs-v3",
        model_id="bosonai/higgs-audio-v3-tts-4b",
        generate=generate_higgs_v3,
        needs_ref_text=True,
        steering_mode="inline",
    ),
    "ming": ModelSpec(
        alias="ming",
        model_id="mlx-community/Ming-omni-tts-16.8B-A3B-bf16",
        generate=generate_ming,
        needs_ref_text=True,
        steering_mode="instruct",
    ),
    "omnivoice": ModelSpec(
        alias="omnivoice",
        model_id="mlx-community/OmniVoice-bf16",
        generate=generate_omnivoice,
        needs_ref_text=True,
        steering_mode="limited_inline",
    ),
    "qwen3-clone-baseline": ModelSpec(
        alias="qwen3-clone-baseline",
        model_id=QWEN3_CLONE_MODEL_ID,
        generate=generate_qwen3_clone_baseline,
        needs_ref_text=True,
        steering_mode="none",
    ),
}

DEFAULT_ALL_MODELS = [
    "voxcpm2",
    "fish",
    "higgs-v3",
    "omnivoice",
    "qwen3-clone-baseline",
]


def selected_model_aliases(model: str | None, run_all: bool) -> list[str]:
    if run_all and model is not None:
        raise typer.BadParameter("Use either --all or --model, not both")
    if run_all:
        return DEFAULT_ALL_MODELS.copy()
    if model is None:
        raise typer.BadParameter("Pass --model MODEL_ALIAS or --all")
    if model not in MODEL_SPECS:
        aliases = ", ".join(sorted(MODEL_SPECS))
        raise typer.BadParameter(f"Unknown model alias {model!r}. Available: {aliases}")
    return [model]


def write_audio_file(audio, sample_rate: int, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = get_unique_filename(output_path)
    sf.write(str(output_path), np.array(audio), sample_rate)
    return output_path


def play_audio(audio, sample_rate: int, verbose: bool) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_file:
        output_path = Path(temp_file.name)
        sf.write(str(output_path), np.array(audio), sample_rate)
        try:
            subprocess.run(["which", "afplay"], check=True, capture_output=True)
            subprocess.run(["afplay", str(output_path)], check=True)
            if verbose:
                eprint("Audio played successfully")
        except subprocess.CalledProcessError:
            eprint("Failed to play audio - afplay not available or playback failed")


def default_output_path(output_dir: Path, timestamp: str, alias: str) -> Path:
    return output_dir / f"{timestamp}_{alias}.wav"


def run_one(
    spec: ModelSpec,
    request: GenerateRequest,
    output_path: Path | None,
    play: bool,
) -> RunResult:
    start = time.perf_counter()
    try:
        generated = spec.generate(request)
        final_output = None
        if play:
            play_audio(generated.audio, generated.sample_rate, request.verbose)
        else:
            if output_path is None:
                raise typer.BadParameter("No output path provided")
            written = write_audio_file(
                generated.audio, generated.sample_rate, output_path
            )
            final_output = str(written)
            if request.verbose:
                eprint(f"{spec.alias}: audio saved to {written}")
        return RunResult(
            alias=spec.alias,
            model_id=spec.model_id,
            status="ok",
            output=final_output,
            sample_rate=generated.sample_rate,
            duration_seconds=round(time.perf_counter() - start, 3),
        )
    except Exception as exc:
        return RunResult(
            alias=spec.alias,
            model_id=spec.model_id,
            status="error",
            output=None,
            sample_rate=None,
            duration_seconds=round(time.perf_counter() - start, 3),
            error=f"{type(exc).__name__}: {exc}",
        )


def write_manifest(
    *,
    output_dir: Path,
    timestamp: str,
    text: str,
    instruct: str | None,
    ref_audio: Path,
    ref_text_file: str | None,
    runs: list[RunResult],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = get_unique_filename(output_dir / f"{timestamp}_manifest.json")
    manifest = {
        "text": text,
        "instruct": instruct,
        "ref_audio": str(ref_audio),
        "ref_text_file": ref_text_file,
        "runs": [run.__dict__ for run in runs],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest_path


def main(
    text: Annotated[
        str | None,
        typer.Argument(help="Text to speak. If omitted, read from stdin."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Model alias: voxcpm2, fish, higgs-v3, ming, omnivoice, qwen3-clone-baseline",
        ),
    ] = None,
    run_all: Annotated[
        bool,
        typer.Option("--all", help="Run the default comparison set."),
    ] = False,
    output: Annotated[
        str | None,
        typer.Option(
            "-o", "--output", help="Output filename; only valid with one model."
        ),
    ] = None,
    output_dir: Annotated[
        str,
        typer.Option("--output-dir", help="Directory for --all outputs."),
    ] = "comparisons",
    language: Annotated[
        str | None,
        typer.Option("-l", "--language", help="Language for TTS (default: English)."),
    ] = None,
    voice: Annotated[
        Path | None,
        typer.Option(
            "--voice", help="Speaker directory; use its newest complete reference."
        ),
    ] = None,
    instruct: Annotated[
        str | None,
        typer.Option(
            "-i",
            "--instruct",
            help="Voice/style instruction. Inline-token models may require model-specific tags.",
        ),
    ] = DEFAULT_INSTRUCT,
    ref_audio: Annotated[
        str | None,
        typer.Option(
            "--ref-audio",
            help="Reference WAV/audio file used for cloning (default: martin.wav).",
        ),
    ] = None,
    ref_text: Annotated[
        str | None,
        typer.Option(
            "--ref-text", help="Reference transcript for the reference audio."
        ),
    ] = None,
    ref_text_file: Annotated[
        str | None,
        typer.Option("--ref-text-file", help="File containing reference transcript."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("-v", "--verbose", help="Enable verbose output."),
    ] = False,
    play: Annotated[
        bool,
        typer.Option("-p", "--play", help="Play output; only valid with one model."),
    ] = False,
):
    """Generate comparable cloned/steered speech outputs across mlx-audio models."""
    aliases = selected_model_aliases(model, run_all)
    if len(aliases) > 1 and output is not None:
        raise typer.BadParameter("--output is only valid when running a single model")
    if len(aliases) > 1 and play:
        raise typer.BadParameter("--play is only valid when running a single model")
    if play and output is not None:
        raise typer.BadParameter("--play and --output cannot be used together")

    resolved_text = resolve_text(text)
    if voice is not None:
        if any(
            value is not None
            for value in (ref_audio, ref_text, ref_text_file, language)
        ):
            raise typer.BadParameter(
                "--voice cannot be combined with --ref-audio, --ref-text, --ref-text-file or --language"
            )
        try:
            ref_audio_path, ref_text, language = resolve_voice(voice)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        ref_text_file = str(ref_audio_path.with_suffix(".txt"))
    else:
        ref_audio_path = Path(ref_audio or "martin.wav")
        if ref_text_file is None and ref_text is None:
            ref_text_file = "martin.txt"
        language = language or "English"
    if not ref_audio_path.is_file():
        raise typer.BadParameter(f"Reference audio file not found: {ref_audio_path}")

    needs_ref_text = any(MODEL_SPECS[alias].needs_ref_text for alias in aliases)
    resolved_ref_text = ref_text if voice is not None else None
    if voice is None and (
        needs_ref_text
        or ref_text is not None
        or (ref_text_file is not None and Path(ref_text_file).exists())
    ):
        resolved_ref_text = resolve_ref_text(ref_text, ref_text_file)

    request = GenerateRequest(
        text=resolved_text,
        ref_audio=ref_audio_path,
        ref_text=resolved_ref_text,
        instruct=instruct,
        language=language,
        verbose=verbose,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = Path(output_dir)
    run_results = []

    for alias in aliases:
        spec = MODEL_SPECS[alias]
        if len(aliases) == 1:
            output_path = (
                Path(output)
                if output
                else default_output_path(out_dir, timestamp, alias)
            )
        else:
            output_path = default_output_path(out_dir, timestamp, alias)

        if verbose:
            eprint(f"Running {alias} ({spec.model_id})")
        result = run_one(spec, request, output_path, play)
        run_results.append(result)
        if result.status == "error":
            eprint(f"{alias}: {result.error}")
            if len(aliases) == 1:
                raise typer.Exit(1)

    manifest_path = write_manifest(
        output_dir=out_dir,
        timestamp=timestamp,
        text=resolved_text,
        instruct=instruct,
        ref_audio=ref_audio_path,
        ref_text_file=ref_text_file,
        runs=run_results,
    )
    if verbose or len(aliases) > 1:
        eprint(f"Manifest written to: {manifest_path}")

    if any(run.status == "error" for run in run_results):
        raise typer.Exit(1)


if __name__ == "__main__":
    app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
    app.command()(main)
    app()
