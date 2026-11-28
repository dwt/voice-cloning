import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "record_voice.py"


def recorder(tmp_path, *, fails=False):
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, signal, sys, time, wave\n"
        + (
            "sys.exit(1)\n"
            if fails
            else "def stop(signum, frame):\n"
            "    with wave.open(sys.argv[-1], 'wb') as out:\n"
            "        out.setnchannels(1)\n"
            "        out.setsampwidth(2)\n"
            "        out.setframerate(24000)\n"
            "        out.writeframes(b'\\x00\\x00' * 240)\n"
            "    sys.exit(255)\n"
            "signal.signal(signal.SIGINT, stop)\n"
            "pathlib.Path(__import__('os').environ['RECORDER_READY']).touch()\n"
            "while True: time.sleep(0.1)\n"
        ),
        encoding="utf-8",
    )
    ffmpeg.chmod(0o755)
    stt = tmp_path / "mlx_audio" / "stt"
    stt.mkdir(parents=True)
    (stt.parent / "__init__.py").touch()
    (stt / "__init__.py").touch()
    (stt / "utils.py").write_text(
        "def load(model_id):\n"
        "    class Model:\n"
        "        def generate(self, path, stream=False):\n"
        "            assert stream\n"
        "            assert path.endswith('.wav')\n"
        "            yield 'Automatischer Vorschlag.'\n"
        "    return Model()\n"
    )
    return {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "RECORDER_READY": str(tmp_path / "recorder-ready"),
    }


def run(
    tmp_path,
    env,
    speaker="anna",
    text="Das habe ich gesagt.\n",
    stop=True,
    language="\n",
):
    Path(env["RECORDER_READY"]).unlink(missing_ok=True)
    process = subprocess.Popen(
        [sys.executable, str(SCRIPT), speaker, "--output-root", str(tmp_path / "var")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if stop and speaker == "anna":
        process.stdin.write(language)
        process.stdin.flush()

        ready = Path(env["RECORDER_READY"])

        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not ready.exists():
            process.kill()
            stdout, stderr = process.communicate(timeout=5)
            raise AssertionError(f"recorder did not start: {stdout} {stderr}")
        process.send_signal(signal.SIGINT)
    stdout, stderr = process.communicate(text, timeout=5)
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def test_records_matching_wav_and_transcript_without_overwriting(tmp_path):
    env = recorder(tmp_path)
    for text in ("Hallo Welt!\n", "Noch einmal.\n"):
        result = run(tmp_path, env, text=text)
        assert result.returncode == 0, result.stderr
    speaker = tmp_path / "var" / "anna"
    assert sorted(p.name for p in speaker.iterdir()) == [
        "reference-001.json",
        "reference-001.txt",
        "reference-001.wav",
        "reference-002.json",
        "reference-002.txt",
        "reference-002.wav",
    ]
    assert (speaker / "reference-001.wav").read_bytes()[:4] == b"RIFF"
    assert (speaker / "reference-001.txt").read_text() == "Hallo Welt!\n"
    assert (speaker / "reference-002.txt").read_text() == "Noch einmal.\n"
    assert json.loads((speaker / "reference-001.json").read_text()) == {
        "language": "de"
    }


def test_accepts_stt_suggestion_with_empty_input(tmp_path):
    result = run(tmp_path, recorder(tmp_path), text="\n")
    assert result.returncode == 0, result.stderr
    transcript = tmp_path / "var" / "anna" / "reference-001.txt"
    assert transcript.read_text() == "Automatischer Vorschlag.\n"


def test_language_is_asked_before_recording_and_saved(tmp_path):
    result = run(tmp_path, recorder(tmp_path), language="en\n")
    assert result.returncode == 0, result.stderr
    metadata = tmp_path / "var" / "anna" / "reference-001.json"
    assert json.loads(metadata.read_text()) == {"language": "en"}


def test_empty_transcript_does_not_save_recording(tmp_path):
    env = recorder(tmp_path)
    (tmp_path / "mlx_audio" / "stt" / "utils.py").write_text(
        "def load(model_id):\n"
        "    class Model:\n"
        "        def generate(self, path, stream=False):\n"
        "            yield ''\n"
        "    return Model()\n"
    )
    result = run(tmp_path, env, text="  \n")
    assert result.returncode != 0
    assert not list((tmp_path / "var" / "anna").glob("*"))


def test_failed_recording_does_not_save_reference(tmp_path):
    result = run(tmp_path, recorder(tmp_path, fails=True), stop=False)
    assert result.returncode != 0
    assert not list((tmp_path / "var" / "anna").glob("*"))


def test_rejects_unsafe_speaker_name_before_recording(tmp_path):
    result = run(tmp_path, recorder(tmp_path), speaker="../other", stop=False)
    assert result.returncode != 0
    assert not (tmp_path / "var").exists()
