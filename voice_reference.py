"""Select the newest complete recording from a speaker directory."""

import json
import re
from pathlib import Path


def resolve_voice(directory: Path) -> tuple[Path, str, str]:
    """Return audio path, exact transcript and language of the newest complete pair."""
    if not directory.is_dir():
        raise ValueError(f"Voice directory not found: {directory}")
    references = (
        wav
        for wav in directory.glob("reference-*.wav")
        if re.fullmatch(r"reference-\d{3,}\.wav", wav.name)
    )
    for wav in sorted(references, key=lambda path: int(path.stem[10:]), reverse=True):
        txt = wav.with_suffix(".txt")
        metadata = wav.with_suffix(".json")
        if not txt.is_file() or not metadata.is_file():
            continue
        try:
            language = json.loads(metadata.read_text(encoding="utf-8"))["language"]
            transcript = txt.read_text(encoding="utf-8").strip()
        except OSError, UnicodeError, ValueError, KeyError, TypeError:
            continue
        if isinstance(language, str) and language and transcript:
            return wav, transcript, language.lower()
    raise ValueError(f"No complete reference (WAV/TXT/JSON) in {directory}")
