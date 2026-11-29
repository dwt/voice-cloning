"""Show an audio spectrogram with its text in the terminal."""

import subprocess
import tempfile
import textwrap
from pathlib import Path


def show_spectrogram(audio: Path, text: str) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        caption = Path(temporary) / "caption.txt"
        caption.write_text(
            "\n".join(
                line for paragraph in text.splitlines() for line in textwrap.wrap(paragraph, 75)
            ),
            encoding="utf-8",
        )
        font = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
        drawtext = (
            f"drawtext={'fontfile=' + str(font) + ':' if font.is_file() else ''}"
            f"textfile={caption}:fontcolor=white:fontsize=40:"
            "box=1:boxcolor=black@0.8:boxborderw=16:x=20:y=h-th-20"
        )
        image = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(audio),
                "-filter_complex", f"[0:a]showspectrumpic=s=1920x1080,{drawtext}[v]",
                "-map", "[v]", "-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "-",
            ],
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["timg", "-"], input=image, check=True)
