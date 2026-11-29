import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import typer
from typer.testing import CliRunner

SCRIPT = Path(__file__).resolve().parents[1] / "q3_tts.py"
spec = importlib.util.spec_from_file_location("q3_tts", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
mlx = ModuleType("mlx")
mlx.core = ModuleType("mlx.core")
utils = ModuleType("mlx_audio.tts.utils")
utils.load_model = lambda _: None
stubs = {"mlx": mlx, "mlx.core": mlx.core, "mlx_audio.tts.utils": utils}
previous = {name: sys.modules.get(name) for name in stubs}
try:
    sys.modules.update(stubs)
    spec.loader.exec_module(module)
finally:
    for name, original in previous.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def test_clone_voice_uses_latest_complete_reference(tmp_path, monkeypatch):
    for number in (1, 2):
        base = tmp_path / f"reference-{number:03d}"
        base.with_suffix(".wav").write_bytes(b"audio")
        base.with_suffix(".txt").write_text(f"Aufnahme {number}\n")
        base.with_suffix(".json").write_text(json.dumps({"language": "de"}))
    (tmp_path / "reference-003.wav").write_bytes(b"incomplete")
    captured = {}
    monkeypatch.setattr(
        module, "load_model", lambda _: SimpleNamespace(sample_rate=24000)
    )
    monkeypatch.setattr(
        module, "generate_audio_clone", lambda model, **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(module, "write_or_play", lambda **kwargs: None)
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--clone", "--voice", str(tmp_path), "Hallo"])
    assert result.exit_code == 0, result.output
    assert captured["ref_audio"] == str(tmp_path / "reference-002.wav")
    assert captured["ref_text"] == "Aufnahme 2"


def test_clone_with_explicit_text_still_works(tmp_path, monkeypatch):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"audio")
    captured = {}
    monkeypatch.setattr(
        module, "load_model", lambda _: SimpleNamespace(sample_rate=24000)
    )
    monkeypatch.setattr(
        module, "generate_audio_clone", lambda model, **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(module, "write_or_play", lambda **kwargs: None)
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(
        app, ["--clone", "--ref-audio", str(ref), "--ref-text", "Wortlaut", "Hallo"]
    )
    assert result.exit_code == 0, result.output
    assert captured["ref_text"] == "Wortlaut"


def test_show_replaces_or_combines_with_play(monkeypatch):
    captured = []
    monkeypatch.setattr(module, "load_model", lambda _: SimpleNamespace(sample_rate=24000))
    monkeypatch.setattr(module, "generate_audio", lambda *args, **kwargs: b"audio")
    monkeypatch.setattr(module, "write_or_play", lambda **kwargs: captured.append(kwargs))
    app = typer.Typer()
    app.command()(module.main)
    for flags, expected_play in ((["--show"], False), (["--show", "--play"], True)):
        result = CliRunner().invoke(app, [*flags, "Hallo"])
        assert result.exit_code == 0, result.output
        assert captured[-1]["spectrogram"] is True
        assert captured[-1]["play"] is expected_play
        assert captured[-1]["text"] == "Hallo"


def test_voice_requires_clone(tmp_path):
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--voice", str(tmp_path), "Hallo"])
    assert result.exit_code != 0
    assert "--clone" in result.output
