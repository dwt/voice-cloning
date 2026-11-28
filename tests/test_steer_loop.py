import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

SCRIPT = Path(__file__).resolve().parents[1] / "steer_loop.py"
spec = importlib.util.spec_from_file_location("steer_loop", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    ("alias", "steering", "expected"),
    [
        ("voxcpm2", "Speak gently", {"instruct": "Speak gently"}),
        ("higgs-v3", "<|emotion:fear|>", {"text": "<|emotion:fear|>Hallo"}),
        ("fish-drama3", "[whispers]", {"text": "[whispers] Hallo"}),
        ("omnivoice", "[sigh]", {"text": "[sigh] Hallo", "language": "de"}),
        ("chatterbox", "0.9", {"exaggeration": 0.9, "lang_code": "de"}),
        (
            "ming3-dense",
            "Speak calmly",
            {"instruct": "Speak calmly", "lang_code": "de"},
        ),
        ("reverb", "1.2", {"speed": 1.2, "lang_code": "de"}),
        ("zonos3-mini", "1.2", {"speed": 1.2, "lang_code": "de"}),
        (
            "moss-v1.5",
            "[pause 1.2s]",
            {"text": "[pause 1.2s] Hallo", "language": "German"},
        ),
    ],
)
def test_model_specific_steering_keeps_reference(alias, steering, expected):
    calls = []

    class Model:
        sample_rate = 24000

        def generate(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(audio=np.zeros(10), sample_rate=24000)

    module.generate_once(
        Model(), module.MODELS[alias], "Hallo", Path("ref.wav"), "Referenz", steering
    )
    assert calls[0]["ref_audio"] == "ref.wav"
    for key, value in expected.items():
        assert calls[0][key] == value


@pytest.mark.parametrize(
    "alias, value",
    [
        ("chatterbox", "loud"),
        ("chatterbox", "2"),
        ("reverb", "0"),
        ("zonos3-mini", "0"),
    ],
)
def test_numeric_steering_rejects_invalid_values(alias, value):
    with pytest.raises(ValueError):
        module.steering_kwargs(module.MODELS[alias], "Hallo", value)


def test_loop_keeps_model_loaded_and_shows_help_before_every_prompt(
    monkeypatch, capsys
):
    inputs = iter(["Speak softly", "Speak excitedly", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    calls = []
    plays = []

    class Model:
        sample_rate = 24000

        def generate(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(audio=np.zeros(10), sample_rate=24000)

    monkeypatch.setattr(module, "play_audio", lambda audio, rate: plays.append(rate))
    module.steering_loop(
        Model(), module.MODELS["voxcpm2"], "Hallo", Path("ref.wav"), None, save=False
    )

    assert len(calls) == 2
    assert len(plays) == 2
    assert capsys.readouterr().err.count("VoxCPM2:") == 3


def reference(directory, number, *, text="Hallo", language="de", complete=True):
    base = directory / f"reference-{number:03d}"
    base.with_suffix(".wav").write_bytes(b"wav")
    base.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    if complete:
        base.with_suffix(".json").write_text(json.dumps({"language": language}))
    return base


def test_voice_uses_newest_complete_reference_with_its_language(tmp_path):
    reference(tmp_path, 1, text="Erste Aufnahme")
    chosen = reference(tmp_path, 2, text="Zweite Aufnahme")
    chosen = reference(tmp_path, 3, text="English recording", language="en")
    reference(tmp_path, 4, complete=False)
    assert module.resolve_voice(tmp_path) == (
        chosen.with_suffix(".wav"),
        "English recording",
        "en",
    )


def test_voice_without_complete_reference_fails(tmp_path):
    reference(tmp_path, 1, complete=False)
    with pytest.raises(ValueError, match="complete"):
        module.resolve_voice(tmp_path)


def test_voice_orders_reference_numbers_numerically(tmp_path):
    reference(tmp_path, 999)
    latest = reference(tmp_path, 1000)
    assert module.resolve_voice(tmp_path)[0] == latest.with_suffix(".wav")


def test_voice_option_passes_reference_to_model(tmp_path, monkeypatch):
    chosen = reference(tmp_path, 1, language="en")
    calls = []

    class Model:
        def generate(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(audio=np.zeros(10), sample_rate=24000)

    for name in ("mlx_audio", "mlx_audio.tts"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    utils = ModuleType("mlx_audio.tts.utils")
    utils.load_model = lambda model_id: Model()
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setattr(module, "play_audio", lambda audio, rate: None)

    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(
        app,
        ["--voice", str(tmp_path), "--model", "ming3-dense", "--no-save", "Hello"],
        input="\nq\n",
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["ref_audio"] == str(chosen.with_suffix(".wav"))
    assert calls[0]["ref_text"] == "Hallo"
    assert calls[0]["lang_code"] == "en"


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("omnivoice", {"language": "en"}),
        ("chatterbox", {"lang_code": "en"}),
        ("ming3-dense", {"lang_code": "en"}),
        ("reverb", {"lang_code": "en"}),
        ("zonos3-mini", {"lang_code": "en"}),
        ("moss-v1.5", {"language": "English"}),
    ],
)
def test_english_language_is_passed_to_supported_models(alias, expected):
    kwargs = module.steering_kwargs(module.MODELS[alias], "Hello", None, "en")
    for key, value in expected.items():
        assert kwargs[key] == value


@pytest.mark.parametrize("alias", ["voxcpm2", "higgs-v3", "fish-drama3"])
def test_models_without_language_control_do_not_receive_ignored_keyword(alias):
    kwargs = module.steering_kwargs(module.MODELS[alias], "Hello", None, "en")
    assert "language" not in kwargs
    assert "lang_code" not in kwargs


def test_voice_rejects_explicit_reference_options(tmp_path):
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(
        app, ["--voice", str(tmp_path), "--ref-audio", "other.wav", "Hallo"]
    )
    assert result.exit_code != 0
    assert "cannot be combined" in result.output
