import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

MODULE_PATH = Path(__file__).resolve().parents[1] / "compare_cloning_models.py"
spec = importlib.util.spec_from_file_location("compare_cloning_models", MODULE_PATH)
assert spec is not None
assert spec.loader is not None
compare = importlib.util.module_from_spec(spec)
sys.modules["compare_cloning_models"] = compare
spec.loader.exec_module(compare)


def test_selected_model_aliases_requires_model_or_all():
    with pytest.raises(typer.BadParameter, match="--model"):
        compare.selected_model_aliases(None, False)


def test_selected_model_aliases_all_uses_default_set():
    assert compare.selected_model_aliases(None, True) == compare.DEFAULT_ALL_MODELS


def test_default_all_models_excludes_ming_models():
    assert "ming" not in compare.DEFAULT_ALL_MODELS
    assert "ming-dense" not in compare.DEFAULT_ALL_MODELS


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

    def fake_run(spec, request, output, play):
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

    def fake_run(spec, request, output, play):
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
    assert requests[0].language == "English"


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
