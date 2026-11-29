from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from spectrogram import show_spectrogram


def test_show_spectrogram_sends_png_with_text_to_timg(tmp_path, monkeypatch):
    audio = tmp_path / "input.wav"
    sf.write(audio, np.zeros(24000), 24000)
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        if command[0] == "ffmpeg":
            text_file = Path(command[command.index("-filter_complex") + 1].split("textfile=")[1].split(":")[0])
            assert text_file.read_text(encoding="utf-8") == "Hallo: Welt!"
            assert kwargs["check"] is True
            return type("Result", (), {"stdout": b"\x89PNG"})()
        assert command == ["timg", "-"]
        assert kwargs["input"] == b"\x89PNG"
        return type("Result", (), {})()

    monkeypatch.setattr("spectrogram.subprocess.run", fake_run)
    show_spectrogram(audio, "Hallo: Welt!")
    assert len(commands) == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_renders_captioned_png(tmp_path, monkeypatch):
    audio = tmp_path / "input.wav"
    sf.write(audio, np.zeros(24000), 24000)
    real_run = subprocess.run
    images = []

    def capture_timg(command, **kwargs):
        if command[0] == "timg":
            images.append(kwargs["input"])
            return subprocess.CompletedProcess(command, 0)
        return real_run(command, **kwargs)

    monkeypatch.setattr("spectrogram.subprocess.run", capture_timg)
    show_spectrogram(audio, "Ein Test")
    assert images[0].startswith(b"\x89PNG\r\n\x1a\n")
