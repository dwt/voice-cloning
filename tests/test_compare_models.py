import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

MODULE_PATH = Path(__file__).resolve().parents[1] / "compare_models.py"
spec = importlib.util.spec_from_file_location("compare_models", MODULE_PATH)
assert spec is not None
assert spec.loader is not None
compare = importlib.util.module_from_spec(spec)
sys.modules["compare_models"] = compare
spec.loader.exec_module(compare)


def test_short_help_alias():
    result = CliRunner().invoke(compare.app, ["-h"])
    assert result.exit_code == 0, result.output
    assert "--model" in result.output
    assert "--show" in result.output


def test_selected_model_aliases_requires_model_or_all():
    with pytest.raises(typer.BadParameter, match="--model"):
        compare.selected_model_aliases(None, False)


def test_ming3_dense_is_not_selectable():
    assert "ming3-dense" not in compare.MODEL_SPECS
    assert "ming3-dense" not in compare.selected_model_aliases(None, True)
    with pytest.raises(typer.BadParameter, match="Unknown model alias"):
        compare.selected_model_aliases("ming3-dense", False)


def test_selected_model_aliases_all_uses_default_set():
    assert compare.selected_model_aliases(None, True) == compare.DEFAULT_ALL_MODELS


def test_all_models_match_shell_comparison():
    assert [(alias, compare.MODEL_SPECS[alias].model_id) for alias in compare.DEFAULT_ALL_MODELS] == [
        ("qwen3", "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"),
        ("voxcpm2", "mlx-community/VoxCPM2-8bit"),
        ("higgs-v3", "bosonai/higgs-audio-v3-tts-4b"),

        ("audio8", "nativ-community/Audio8-TTS-Realistic-0.6b-4bit"),
        ("fish-drama3", "mlx-community/fish-audio-drama-3-4bit"),
        ("omnivoice", "mlx-community/OmniVoice-bf16"),
        ("chatterbox", "mlx-community/chatterbox-multilingual-v3"),
        ("reverb", "nativ-community/Reverb-TTS-bf16"),
        ("zonos3-mini", "mlx-community/ZONOS3-Mini"),
        ("moss-v1.5", "OpenMOSS-Team/MOSS-TTS-v1.5"),
        ("voxcpm2-urgent", "mlx-community/VoxCPM2-8bit"),
        ("higgs-v3-urgent", "bosonai/higgs-audio-v3-tts-4b"),
    ]
    assert set(compare.MODEL_SPECS) == set(compare.DEFAULT_ALL_MODELS)


def test_new_models_use_reference_and_model_specific_language(monkeypatch, tmp_path):
    captured = []

    class FakeModel:
        sample_rate = 24_000

        def generate(self, **kwargs):
            captured.append(kwargs)
            yield compare.GeneratedAudio(np.zeros(10), 24_000, "fake", "fake")

    monkeypatch.setattr(compare, "load_model", lambda model_id: FakeModel())
    request = compare.GenerateRequest("Hallo", tmp_path / "ref.wav", "Referenz", None, "German", False)
    for alias in ("audio8", "fish-drama3", "chatterbox", "reverb", "zonos3-mini", "moss-v1.5"):
        compare.MODEL_SPECS[alias].generate(request)
    for kwargs in captured:
        assert kwargs["text"] == "Hallo"
        assert kwargs["ref_audio"] == str(request.ref_audio)
    assert captured[0]["ref_text"] == "Referenz"
    assert captured[2]["exaggeration"] == 0.1
    assert captured[2]["lang_code"] == "de"
    assert captured[5]["language"] == "German"
    compare.MODEL_SPECS["moss-v1.5"].generate(
        compare.GenerateRequest("Hallo", tmp_path / "ref.wav", "Referenz", None, "de", False)
    )
    assert captured[-1]["language"] == "German"


def test_urgent_samples_do_not_steer_baseline(monkeypatch, tmp_path):
    captured = []

    class FakeModel:
        sample_rate = 24_000

        def generate(self, **kwargs):
            captured.append(kwargs)
            yield compare.GeneratedAudio(np.zeros(10), 24_000, "fake", "fake")

    monkeypatch.setattr(compare, "load_model", lambda model_id: FakeModel())
    request = compare.GenerateRequest("Hallo", tmp_path / "ref.wav", "Referenz", None, "German", False)
    for alias in ("voxcpm2", "higgs-v3", "voxcpm2-urgent", "higgs-v3-urgent"):
        compare.MODEL_SPECS[alias].generate(request)
    assert captured[0]["instruct"] is None
    assert captured[1]["text"] == "Hallo"
    assert captured[2]["instruct"] == "Speak urgently, with restrained anxiety."
    assert captured[3]["text"] == "<|emotion:fear|><|prosody:expressive_high|>Hallo"


def test_selected_model_aliases_rejects_unknown_model():
    with pytest.raises(typer.BadParameter, match="Unknown model alias"):
        compare.selected_model_aliases("not-a-model", False)


def test_prefix_fish_text_wraps_free_form_instruction():
    assert compare.prefix_fish_text("Hello", "whisper") == "[whisper] Hello"


def test_prefix_fish_text_preserves_existing_inline_tag():
    assert compare.prefix_fish_text("Hello", "[excited]") == "[excited] Hello"


def test_prefix_higgs_text_uses_known_preset():
    assert compare.prefix_higgs_text("Hello", "amused").startswith(
        "<|emotion:amusement|><|prosody:expressive_high|>"
    )


def test_prefix_higgs_text_does_not_invent_tokens_for_free_form_instruction():
    assert compare.prefix_higgs_text("Hello", "speak like a pirate") == "Hello"


def test_generate_voxcpm2_uses_warmup_patch(monkeypatch, tmp_path):
    captured = {}

    class FakeModel:
        sample_rate = 48_000

        def generate(self, **kwargs):
            captured.update(kwargs)
            yield compare.GeneratedAudio(
                audio=np.zeros(10, dtype=np.float32),
                sample_rate=48_000,
                model_alias="voxcpm2",
                model_id="fake",
            )

    monkeypatch.setattr(compare, "load_model", lambda model_id: FakeModel())

    request = compare.GenerateRequest(
        text="Hallo",
        ref_audio=tmp_path / "ref.wav",
        ref_text="reference",
        instruct="calm",
        language="German",
        verbose=False,
    )

    result = compare.generate_voxcpm2(request)

    assert result.sample_rate == 48_000
    assert captured["warmup_patches"] == 1


def test_joined_audio_result_keeps_all_chunks():
    chunks = [
        compare.GeneratedAudio(np.ones(3), 24000, "fake", "fake"),
        compare.GeneratedAudio(np.ones(2) * 2, 24000, "fake", "fake"),
    ]
    result = compare.first_audio_result(iter(chunks), "fake")
    assert result.audio.tolist() == [1, 1, 1, 2, 2]


def test_run_one_hides_library_load_output_but_shows_model(tmp_path, capsys, caplog):
    def noisy_generate(request):
        print("Loaded speech tokenizer from /cache/tokenizer")
        print("Fetching 12 files: 100%", file=sys.stderr)
        logging.getLogger("transformers.configuration_utils").warning(
            "You are using a model of type qwen3_tts"
        )
        return compare.GeneratedAudio(np.zeros(20), 16000, "qwen3", "repo/qwen3")

    spec = compare.ModelSpec("qwen3", "repo/qwen3", noisy_generate)
    request = compare.GenerateRequest("Hallo", tmp_path / "ref.wav", None, None, "German", False)
    result = compare.run_one(spec, request, tmp_path / "out.wav", play=False)

    assert result.status == "ok"
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "qwen3 (repo/qwen3)\n"
    assert "You are using a model of type" not in caplog.text


def test_run_one_failure_restores_logging_and_reports_error(tmp_path):
    logger = logging.getLogger("transformers.configuration_utils")
    previous_level = logger.level

    def failing_generate(request):
        raise RuntimeError("model could not be loaded")

    spec = compare.ModelSpec("qwen3", "repo/qwen3", failing_generate)
    request = compare.GenerateRequest("Hallo", tmp_path / "ref.wav", None, None, "German", False)
    result = compare.run_one(spec, request, tmp_path / "out.wav", play=False)

    assert result.error == "RuntimeError: model could not be loaded"
    assert logger.level == previous_level


def test_run_one_verbose_preserves_library_output(tmp_path, capsys):
    def noisy_generate(request):
        print("Loaded speech tokenizer from /cache/tokenizer")
        print("Fetching 12 files: 100%", file=sys.stderr)
        return compare.GeneratedAudio(np.zeros(20), 16000, "qwen3", "repo/qwen3")

    spec = compare.ModelSpec("qwen3", "repo/qwen3", noisy_generate)
    request = compare.GenerateRequest("Hallo", tmp_path / "ref.wav", None, None, "German", True)
    result = compare.run_one(spec, request, tmp_path / "out.wav", play=False)

    assert result.status == "ok"
    output = capsys.readouterr()
    assert "Loaded speech tokenizer" in output.out
    assert "Fetching 12 files" in output.err


def test_run_one_writes_audio_with_fake_adapter(tmp_path):
    def fake_generate(request):
        return compare.GeneratedAudio(
            audio=np.zeros(200, dtype=np.float32),
            sample_rate=16_000,
            model_alias="fake",
            model_id="fake/model",
        )

    spec = compare.ModelSpec(
        alias="fake", model_id="fake/model", generate=fake_generate
    )
    request = compare.GenerateRequest(
        text="Hello",
        ref_audio=tmp_path / "ref.wav",
        ref_text="reference",
        instruct="calm",
        language="English",
        verbose=False,
    )

    result = compare.run_one(spec, request, tmp_path / "out.wav", play=False)

    assert result.status == "ok"
    assert result.output == str(tmp_path / "out.wav")
    assert Path(result.output).exists()
    assert result.sample_rate == 16_000


def test_all_saves_and_plays_each_sample_in_order(tmp_path, monkeypatch):
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"reference")
    played = []

    def generate(alias):
        def sample(request):
            assert request.ref_text == "Referenz"
            return compare.GeneratedAudio(np.zeros(20), 16000, alias, alias)
        return sample

    aliases = ("first", "second")
    monkeypatch.setattr(compare, "DEFAULT_ALL_MODELS", list(aliases))
    monkeypatch.setattr(compare, "MODEL_SPECS", {
        alias: compare.ModelSpec(alias, alias, generate(alias), needs_ref_text=True)
        for alias in aliases
    })

    def fake_run(command, **kwargs):
        assert command[0] == "afplay"
        path = Path(command[1])
        assert path.exists()
        played.append(path)

    monkeypatch.setattr(compare.subprocess, "run", fake_run)
    app = typer.Typer()
    app.command()(compare.main)
    result = CliRunner().invoke(app, [
        "--all", "--ref-audio", str(ref), "--ref-text", "Referenz",
        "--output-dir", str(tmp_path), "Hallo",
    ])
    assert result.exit_code == 0, result.output
    assert [path.stem.split("_")[-1] for path in played] == list(aliases)
    manifest = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())
    assert [run["output"] for run in manifest["runs"]] == [str(path) for path in played]
    assert "Manifest written to:" not in result.output


def test_all_records_playback_failure_and_continues(tmp_path, monkeypatch):
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"reference")
    aliases = ("first", "second")
    monkeypatch.setattr(compare, "DEFAULT_ALL_MODELS", list(aliases))
    monkeypatch.setattr(compare, "MODEL_SPECS", {
        alias: compare.ModelSpec(
            alias, alias,
            lambda request, alias=alias: compare.GeneratedAudio(np.zeros(20), 16000, alias, alias),
            needs_ref_text=True,
        ) for alias in aliases
    })
    played = []

    def fake_run(command, **kwargs):
        played.append(command[1])
        if "first" in command[1]:
            raise compare.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(compare.subprocess, "run", fake_run)
    app = typer.Typer()
    app.command()(compare.main)
    result = CliRunner().invoke(app, [
        "--all", "--ref-audio", str(ref), "--ref-text", "Referenz",
        "--output-dir", str(tmp_path), "Hallo",
    ])
    assert result.exit_code == 1
    assert len(played) == 2
    manifest = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())
    assert [run["status"] for run in manifest["runs"]] == ["error", "ok"]
    assert Path(manifest["runs"][0]["output"]).is_file()


def test_write_manifest_records_runs(tmp_path):
    manifest = compare.write_manifest(
        output_dir=tmp_path,
        timestamp="2026-06-14_120000",
        text="Hello",
        instruct="calm",
        ref_audio=Path("martin.wav"),
        ref_text_file="martin.txt",
        runs=[
            compare.RunResult(
                alias="fake",
                model_id="fake/model",
                status="ok",
                output="out.wav",
                sample_rate=16_000,
                duration_seconds=0.1,
            )
        ],
    )

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["text"] == "Hello"
    assert data["runs"][0]["alias"] == "fake"
    assert data["runs"][0]["status"] == "ok"


def test_voice_uses_latest_reference_and_language(tmp_path, monkeypatch):
    for number, language in ((1, "de"), (2, "en")):
        base = tmp_path / f"reference-{number:03d}"
        base.with_suffix(".wav").write_bytes(b"audio")
        base.with_suffix(".txt").write_text(f"recording {number}\n")
        base.with_suffix(".json").write_text(json.dumps({"language": language}))
    (tmp_path / "reference-003.wav").write_bytes(b"incomplete")
    requests = []

    def fake_run(spec, request, output, play, play_saved=False):
        requests.append(request)
        return compare.RunResult(
            spec.alias, spec.model_id, "ok", str(output), 24000, 1.0
        )

    monkeypatch.setattr(compare, "run_one", fake_run)
    app = typer.Typer()
    app.command()(compare.main)
    result = CliRunner().invoke(
        app, ["--model", "voxcpm2", "--voice", str(tmp_path), "Hello"]
    )
    assert result.exit_code == 0, result.output
    assert requests[0].ref_audio == tmp_path / "reference-002.wav"
    assert requests[0].ref_text == "recording 2"
    assert requests[0].language == "en"


def test_explicit_ref_text_still_works(tmp_path, monkeypatch):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"audio")
    requests = []

    def fake_run(spec, request, output, play, play_saved=False):
        requests.append(request)
        return compare.RunResult(
            spec.alias, spec.model_id, "ok", str(output), 24000, 1.0
        )

    monkeypatch.setattr(compare, "run_one", fake_run)
    app = typer.Typer()
    app.command()(compare.main)
    result = CliRunner().invoke(
        app,
        [
            "--model",
            "voxcpm2",
            "--ref-audio",
            str(ref),
            "--ref-text",
            "Wortlaut",
            "Hallo",
        ],
    )
    assert result.exit_code == 0, result.output
    assert requests[0].ref_text == "Wortlaut"
    assert requests[0].language == "German"


def test_voice_rejects_explicit_reference(tmp_path):
    app = typer.Typer()
    app.command()(compare.main)
    result = CliRunner().invoke(
        app,
        [
            "--model",
            "voxcpm2",
            "--voice",
            str(tmp_path),
            "--ref-audio",
            "other.wav",
            "Hello",
        ],
    )
    assert result.exit_code != 0
    assert "--voice" in result.output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
