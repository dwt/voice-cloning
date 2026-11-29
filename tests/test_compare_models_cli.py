import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "compare_models_cli.sh"


def test_cli_comparison_uses_same_reference_and_keeps_styles_separate(tmp_path):
    ref_audio = tmp_path / "my reference.wav"
    ref_audio.write_bytes(b"fake audio")
    ref_text = tmp_path / "reference text.txt"
    ref_text.write_text("Das ist die Originalaufnahme.\n", encoding="utf-8")
    output = tmp_path / "results"
    cli = tmp_path / "fake-tts"
    cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "def value(flag): return args[args.index(flag) + 1]\n"
        "out = pathlib.Path(value('--output_path'))\n"
        "(out / (value('--file_prefix') + '.json')).write_text(json.dumps(args))\n"
        "(out / (value('--file_prefix') + '.wav')).write_bytes(b'fake wav')\n",
        encoding="utf-8",
    )
    cli.chmod(0o755)
    afplay = tmp_path / "afplay"
    afplay.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$PLAY_LOG"\n')
    afplay.chmod(0o755)
    play_log = tmp_path / "played.txt"

    text = "Hallo, hier spricht eine neue Stimme!"
    result = subprocess.run(
        ["sh", str(SCRIPT), str(ref_audio), str(ref_text), text, str(output)],
        env={
            **os.environ,
            "MLX_AUDIO_TTS": str(cli),
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PLAY_LOG": str(play_log),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    runs = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in output.glob("*.json")
    }
    expected_models = {
        "qwen3": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
        "voxcpm2": "mlx-community/VoxCPM2-8bit",
        "higgs-v3": "bosonai/higgs-audio-v3-tts-4b",
        "audio8": "nativ-community/Audio8-TTS-Realistic-0.6b-4bit",
        "fish-drama3": "mlx-community/fish-audio-drama-3-4bit",
        "omnivoice": "mlx-community/OmniVoice-bf16",
        "chatterbox": "mlx-community/chatterbox-multilingual-v3",
        "reverb": "nativ-community/Reverb-TTS-bf16",
        "zonos3-mini": "mlx-community/ZONOS3-Mini",
        "moss-v1.5": "OpenMOSS-Team/MOSS-TTS-v1.5",
        "voxcpm2-urgent": "mlx-community/VoxCPM2-8bit",
        "higgs-v3-urgent": "bosonai/higgs-audio-v3-tts-4b",

    }
    assert set(runs) == set(expected_models)
    for label, args in runs.items():
        assert args[args.index("--model") + 1] == expected_models[label]
        assert args[args.index("--ref_audio") + 1] == str(ref_audio)
        assert args[args.index("--ref_text") + 1] == "Das ist die Originalaufnahme."
        assert args[args.index("--lang_code") + 1] == (
            "German" if label == "qwen3" else "de"
        )
        assert "--join_audio" in args
        spoken = args[args.index("--text") + 1]
        if label == "higgs-v3-urgent":
            assert spoken.endswith(text) and spoken != text
        else:
            assert spoken == text
    assert runs["chatterbox"][runs["chatterbox"].index("--exaggeration") + 1] == "0.1"
    assert "--exaggeration" not in runs["voxcpm2"]
    assert "--instruct" in runs["voxcpm2-urgent"]
    assert all(
        "--instruct" not in args
        for label, args in runs.items()
        if label != "voxcpm2-urgent"
    )
    assert len((output / "results.tsv").read_text().splitlines()) == 13
    assert play_log.read_text().splitlines() == [
        str(output / f"{label}.wav")
        for label in (
            "qwen3", "voxcpm2", "higgs-v3", "audio8",
            "fish-drama3", "omnivoice", "chatterbox", "reverb",
            "zonos3-mini", "moss-v1.5", "voxcpm2-urgent", "higgs-v3-urgent",
        )
    ]


def test_play_reuses_existing_wavs_without_generating_or_modifying_files(tmp_path):
    output = tmp_path / "existing results"
    output.mkdir()
    (output / "higgs-v3.wav").write_bytes(b"higgs")
    (output / "qwen3.wav").write_bytes(b"qwen")
    (output / "results.tsv").write_text("unchanged")
    afplay = tmp_path / "afplay"
    afplay.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$PLAY_LOG"\n')
    afplay.chmod(0o755)
    play_log = tmp_path / "played.txt"

    result = subprocess.run(
        ["sh", str(SCRIPT), "--play", str(output)],
        env={
            **os.environ,
            "MLX_AUDIO_TTS": str(tmp_path / "missing-tts"),
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PLAY_LOG": str(play_log),
        },
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert play_log.read_text().splitlines() == [
        str(output / "qwen3.wav"), str(output / "higgs-v3.wav")
    ]
    assert sorted(path.name for path in output.iterdir()) == [
        "higgs-v3.wav", "qwen3.wav", "results.tsv"
    ]
    assert (output / "results.tsv").read_text() == "unchanged"


def test_default_output_hashes_all_inputs_and_reuses_existing_audio(tmp_path):
    script = tmp_path / "compare_models_cli.sh"
    shutil.copyfile(SCRIPT, script)
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"audio")
    transcript = tmp_path / "reference.txt"
    transcript.write_text("Original text")
    cli = tmp_path / "fake-tts"
    cli.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$CALL_LOG"\n'
        'while [ "$1" != "--output_path" ]; do shift; done\n'
        'output=$2\n'
        'while [ "$1" != "--file_prefix" ]; do shift; done\n'
        'touch "$output/$2.wav"\n'
    )
    cli.chmod(0o755)
    afplay = tmp_path / "afplay"
    afplay.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$PLAY_LOG"\n')
    afplay.chmod(0o755)
    call_log = tmp_path / "calls.txt"
    play_log = tmp_path / "played.txt"
    text = "Hallo, ein fester Vergleich."

    def expected_output(spoken_text):
        inputs = (
            script.read_bytes(),
            ref.read_bytes(),
            transcript.read_bytes(),
            spoken_text.encode(),
        )
        fingerprints = "".join(
            hashlib.sha256(data).hexdigest() + "\n" for data in inputs
        )
        digest = hashlib.sha256(fingerprints.encode()).hexdigest()
        return tmp_path / "comparisons" / f"cli-{digest}"

    output = expected_output(text)
    env = {
        **os.environ,
        "MLX_AUDIO_TTS": str(cli),
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "CALL_LOG": str(call_log),
        "PLAY_LOG": str(play_log),
    }
    args = ["sh", str(script), str(ref), str(transcript), text]
    first = subprocess.run(args, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert output.is_dir()
    assert len(call_log.read_text().splitlines()) == 12

    second = subprocess.run(
        args,
        env={**env, "MLX_AUDIO_TTS": str(tmp_path / "not-installed")},
        capture_output=True,
        text=True,
    )
    assert second.returncode == 0, second.stderr
    assert len(call_log.read_text().splitlines()) == 12
    assert len(play_log.read_text().splitlines()) == 24

    (output / "qwen3.wav").unlink()
    partial = subprocess.run(args, env=env, capture_output=True, text=True)
    assert partial.returncode == 0, partial.stderr
    assert len(call_log.read_text().splitlines()) == 13
    assert (output / "qwen3.wav").exists()
    assert len(play_log.read_text().splitlines()) == 36

    ref.write_bytes(b"new audio")
    changed_ref = expected_output(text)
    assert changed_ref != output
    assert subprocess.run(args, env=env, capture_output=True).returncode == 0
    assert changed_ref.is_dir()

    transcript.write_text("Changed transcript")
    changed_transcript = expected_output(text)
    assert changed_transcript != changed_ref
    assert subprocess.run(args, env=env, capture_output=True).returncode == 0
    assert changed_transcript.is_dir()

    script.write_bytes(script.read_bytes() + b"\n# changed\n")
    changed_script = expected_output(text)
    assert changed_script != changed_transcript
    assert subprocess.run(args, env=env, capture_output=True).returncode == 0
    assert changed_script.is_dir()

    new_text = "Ein anderer Satz."
    changed_text = expected_output(new_text)
    assert changed_text != changed_script
    assert subprocess.run(args[:-1] + [new_text], env=env, capture_output=True).returncode == 0
    assert changed_text.is_dir()
    assert len(call_log.read_text().splitlines()) == 61


def test_play_rejects_empty_comparison_directory(tmp_path):
    output = tmp_path / "empty"
    output.mkdir()
    afplay = tmp_path / "afplay"
    afplay.write_text("#!/bin/sh\nexit 0\n")
    afplay.chmod(0o755)
    result = subprocess.run(
        ["sh", str(SCRIPT), "--play", str(output)],
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "No comparison audio" in result.stderr


def test_cli_comparison_does_not_overwrite_existing_outputs(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep")
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"audio")
    transcript = tmp_path / "ref.txt"
    transcript.write_text("Hallo")
    result = subprocess.run(
        ["sh", str(SCRIPT), str(ref), str(transcript), "Test", str(existing)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert marker.read_text() == "keep"
