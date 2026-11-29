import importlib.util
import io
import json
import subprocess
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


def test_higgs_default_text_is_offered_before_loading_model(monkeypatch):
    class TerminalInput(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(module.sys, "stdin", TerminalInput())
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert module.resolve_spoken_text(None, default=module.HIGGS_DEFAULT_TEXT) == (
        "<|prosody:expressive_high|>Aussprache <|prosody:pause|> "
        "<|sfx:cough|>ahem, mit verschiedenen prosodien."
    )


@pytest.mark.parametrize(
    "alias, expected_default",
    [
        ("higgs-v3", module.HIGGS_DEFAULT_TEXT),
        ("fish-drama3", "[whispers] Hallo, das ist ein Test meiner geklonten Stimme."),
    ],
)
def test_inline_tag_main_uses_example_as_initial_text(
    alias, expected_default, tmp_path, monkeypatch
):
    reference(tmp_path, 1)
    defaults = []
    prompts = []
    monkeypatch.setattr(
        module,
        "resolve_spoken_text",
        lambda text, default=None: defaults.append(default) or default,
    )
    for name in ("mlx_audio", "mlx_audio.tts"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    utils = ModuleType("mlx_audio.tts.utils")
    utils.load_model = lambda model_id: object()
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setattr(
        module,
        "steering_loop",
        lambda model, spec, text, ref_audio, ref_text, **kwargs: prompts.append(text),
    )
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--voice", str(tmp_path), "--model", alias])
    assert result.exit_code == 0, result.output
    assert defaults == [expected_default]
    assert prompts == [expected_default]


def test_higgs_text_is_prefilled_in_terminal(monkeypatch):
    class TerminalInput(io.StringIO):
        def isatty(self):
            return True

    hooks = []
    inserted = []
    readline = ModuleType("readline")
    readline.set_startup_hook = lambda hook=None: hooks.append(hook)
    readline.insert_text = inserted.append
    monkeypatch.setitem(sys.modules, "readline", readline)
    monkeypatch.setattr(module.sys, "stdin", TerminalInput())

    def answer(prompt):
        hooks[-1]()
        assert prompt == "higgs text> "
        return "Geänderter Text"

    monkeypatch.setattr("builtins.input", answer)
    assert module.edit_higgs_text("Hallo <|emotion:fear|>Welt") == "Geänderter Text"
    assert inserted == ["Hallo <|emotion:fear|>Welt"]
    assert hooks[-1] is None


@pytest.mark.parametrize(
    "alias",
    [
        "voxcpm2",
        "omnivoice",
        "chatterbox",
        "ming3-dense",
        "reverb",
        "zonos3-mini",
        "moss-v1.5",
    ],
)
def test_other_models_offer_working_steering_examples(alias, monkeypatch):
    prompts = []
    responses = iter(["", "q"])

    def answer(prompt):
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr(module, "play_audio", lambda audio, rate: None)
    calls = []

    class Model:
        def generate(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(audio=np.zeros(10), sample_rate=24000)

    spec = module.MODELS[alias]
    assert spec.example_steering
    module.steering_loop(
        Model(), spec, "Hallo", Path("ref.wav"), "Referenz", save=False
    )
    assert len(calls) == 1
    assert spec.example_steering in prompts[0]
    assert calls[0] == {
        **module.steering_kwargs(spec, "Hallo", spec.example_steering),
        "ref_audio": "ref.wav",
        **({"ref_text": "Referenz"} if spec.needs_ref_text else {}),
    }


@pytest.mark.parametrize(
    "alias, initial, edited",
    [
        ("higgs-v3", "Hallo Welt!", "Hallo <|emotion:amusement|>Welt!"),
        ("fish-drama3", "Hallo Welt!", "[whispers] Hallo [laughs] Welt!"),
    ],
)
def test_inline_tag_loop_edits_full_text_and_reuses_last_version(
    alias, initial, edited, monkeypatch
):
    prompts = []
    responses = iter([edited, "", "q"])

    def answer(prompt):
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr(module, "play_audio", lambda audio, rate: None)
    calls = []

    class Model:
        def generate(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(audio=np.zeros(10), sample_rate=24000)

    module.steering_loop(
        Model(),
        module.MODELS[alias],
        initial,
        Path("ref.wav"),
        "Referenz",
        save=False,
    )
    assert [call["text"] for call in calls] == [edited, edited]
    assert all(call["ref_text"] == "Referenz" for call in calls)
    assert initial in prompts[0]
    assert edited in prompts[1]
    label = "higgs" if alias == "higgs-v3" else "fish-drama3"
    assert all(prompt.startswith(f"{label} text> ") for prompt in prompts)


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


def test_help_explains_voice_replaces_explicit_reference_options():
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.output.split())
    assert (
        "Without --voice or custom reference options, select a speaker from var/ with fzf."
        in help_text
    )
    assert (
        "Do not combine --voice with --ref-audio, --ref-text or --ref-text-file."
        in help_text
    )


def test_model_picker_lists_aliases_and_model_ids(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(
            args, 0, "higgs-v3\tbosonai/higgs-audio-v3-tts-4b\n", ""
        )

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    assert module.select_model() == "higgs-v3"
    args, kwargs = calls[0]
    assert args[0] == "fzf"
    assert kwargs["check"] is False
    for alias, spec in module.MODELS.items():
        assert f"{alias}\t{spec.model_id}" in kwargs["input"]


def test_missing_fzf_suggests_explicit_model(monkeypatch):
    def missing_fzf(*args, **kwargs):
        raise FileNotFoundError("fzf")

    monkeypatch.setattr(module.subprocess, "run", missing_fzf)
    with pytest.raises(typer.BadParameter, match="fzf is required without --model"):
        module.select_model()


def test_cancelled_model_picker_stops_without_loading_voice(monkeypatch):
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 130, "", ""),
    )
    with pytest.raises(typer.Exit):
        module.select_model()


def test_voice_picker_lists_only_complete_speakers(tmp_path, monkeypatch):
    root = tmp_path / "var"
    root.mkdir()
    for name in ("martin", "other"):
        speaker = root / name
        speaker.mkdir()
        reference(speaker, 1)
    incomplete = root / "incomplete"
    incomplete.mkdir()
    reference(incomplete, 1, complete=False)
    (root / "not-a-speaker.txt").write_text("hi")
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, "martin\n", "")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    assert module.select_voice().resolve() == root / "martin"
    args, kwargs = calls[0]
    assert args[0] == "fzf"
    assert kwargs["input"] == "martin\nother\n"


def test_cancelled_voice_picker_stops(monkeypatch, tmp_path):
    speaker = tmp_path / "var" / "martin"
    speaker.mkdir(parents=True)
    reference(speaker, 1)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 130, "", ""),
    )
    with pytest.raises(typer.Exit):
        module.select_voice()


def test_no_voice_references_suggests_explicit_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(typer.BadParameter, match="No complete voice references"):
        module.select_voice()


def test_selected_voice_uses_latest_recording(tmp_path, monkeypatch):
    voice_dir = tmp_path / "var" / "martin"
    voice_dir.mkdir(parents=True)
    reference(voice_dir, 1)
    chosen = reference(voice_dir, 2, text="Neueste Aufnahme", language="en")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "select_voice", lambda: voice_dir)
    monkeypatch.setattr(module, "select_model", lambda: "ming3-dense")
    events = []

    def spoken_text(text, default=None):
        events.append("text prompt")
        return "Hello"

    def show(*args, **kwargs):
        events.append(args[0])
        print(*args, file=sys.stderr, **kwargs)

    monkeypatch.setattr(module, "resolve_spoken_text", spoken_text)
    monkeypatch.setattr(module, "eprint", show)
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
    result = CliRunner().invoke(app, ["--no-save"], input="\nq\n")
    assert result.exit_code == 0, result.output
    selected = "Selected model: ming3-dense (mlx-community/Ming-3.0-tts-0.5B-bf16)"
    assert selected in result.output
    assert events.index(selected) < events.index("text prompt")
    assert Path(calls[0]["ref_audio"]).resolve() == chosen.with_suffix(".wav").resolve()
    assert calls[0]["ref_text"] == "Neueste Aufnahme"
    assert calls[0]["text"] == "Hello"
    assert calls[0]["lang_code"] == "en"


def test_spoken_text_prompts_on_terminal(monkeypatch):
    class TerminalInput(io.StringIO):
        def isatty(self):
            return True

        def read(self, *args):
            pytest.fail("terminal input must not wait for EOF")

    prompts = []
    monkeypatch.setattr(module.sys, "stdin", TerminalInput())
    monkeypatch.setattr(
        "builtins.input", lambda prompt: (prompts.append(prompt), "  Hallo!  ")[1]
    )
    assert module.resolve_spoken_text(None) == "Hallo!"
    assert prompts == ["Text to speak: "]


def test_spoken_text_reads_pipe_without_prompt(monkeypatch):
    monkeypatch.setattr(module.sys, "stdin", io.StringIO("  Hallo aus der Pipe!\n"))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("must not prompt"))
    assert module.resolve_spoken_text(None) == "Hallo aus der Pipe!"


def test_list_models_needs_no_text_or_reference():
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--list-models"])
    assert result.exit_code == 0, result.output
    for alias, spec in module.MODELS.items():
        assert f"{alias}\t{spec.model_id}" in result.output


def test_custom_transcript_without_custom_audio_is_rejected():
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--ref-text", "Hallo", "Hello"])
    assert result.exit_code != 0
    assert "--ref-audio" in result.output


def test_voice_option_passes_reference_to_model(tmp_path, monkeypatch):
    monkeypatch.setattr(
        module, "select_model", lambda: pytest.fail("fzf must be skipped")
    )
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


@pytest.mark.parametrize("explicit_voice", [False, True])
def test_language_overrides_voice_output_not_reference(
    tmp_path, monkeypatch, explicit_voice
):
    voice_dir = tmp_path / "var" / "martin"
    voice_dir.mkdir(parents=True)
    chosen = reference(voice_dir, 1, text="English reference", language="en")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "select_voice", lambda: voice_dir)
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
    args = ["--model", "ming3-dense", "--language", "de", "--no-save", "Hallo"]
    if explicit_voice:
        args[:0] = ["--voice", str(voice_dir)]
    result = CliRunner().invoke(app, args, input="\nq\n")
    assert result.exit_code == 0, result.output
    assert Path(calls[0]["ref_audio"]).resolve() == chosen.with_suffix(".wav").resolve()
    assert calls[0]["ref_text"] == "English reference"
    assert calls[0]["lang_code"] == "de"
    assert json.loads(chosen.with_suffix(".json").read_text())["language"] == "en"


def test_explicit_reference_language_is_forwarded(tmp_path, monkeypatch):
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"wav")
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
        [
            "--ref-audio",
            str(wav),
            "--model",
            "reverb",
            "--ref-text",
            "Hello",
            "--language",
            "en",
            "--no-save",
            "Hello",
        ],
        input="\nq\n",
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["lang_code"] == "en"


def test_voice_rejects_unsupported_language(tmp_path):
    reference(tmp_path, 1, language="xx")
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(app, ["--voice", str(tmp_path), "Hello"])
    assert result.exit_code != 0
    assert "Unsupported language" in result.output


def test_voice_rejects_explicit_reference_options(tmp_path):
    app = typer.Typer()
    app.command()(module.main)
    result = CliRunner().invoke(
        app, ["--voice", str(tmp_path), "--ref-audio", "other.wav", "Hallo"]
    )
    assert result.exit_code != 0
    assert "cannot be combined" in result.output
