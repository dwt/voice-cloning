# Voice Cloning + Steering Comparison Plan

Goal: build a local script, similar in shape to `q3_tts.py`, that can generate the same text with multiple `mlx-audio` TTS models so I can compare which model gives the best result for my voice cloning + speech steering use case.

## Requirement

I want models that can do both at the same time:

1. **Voice cloning**: use a reference voice recording, e.g. `martin.wav`, plus transcript where required.
2. **Voice steering / speech design**: control how the text is spoken, either:
   - inline in the text, e.g. `[whisper] Hello`, or
   - through a separate instruction string, e.g. `--instruct "Speak calmly, slowly, with warmth."`

## Model shortlist

These models look like the best candidates in `mlx-audio` for simultaneous cloning + steering.

| Model | Model ID | Cloning input | Steering mechanism | Notes |
|---|---|---|---|---|
| Higgs Audio v3 | `bosonai/higgs-audio-v3-tts-4b` | `ref_audio` + `ref_text` | Inline control tokens in `text`, e.g. `<\|emotion:amusement\|><\|prosody:expressive_high\|>` | Strong match. Explicitly supports zero-shot voice cloning plus inline emotion/style/prosody controls. Non-commercial/research license upstream. |
| Ming Omni TTS | `mlx-community/Ming-omni-tts-16.8B-A3B-bf16` | `ref_audio` + ideally exact `ref_text` | Separate `instruct` string | Strong match. Docs include cloning plus speed, pitch, volume, emotion, and accent/dialect examples. Very large model. |
| Ming Omni Dense | `mlx-community/Ming-omni-tts-0.5B-bf16` | `ref_audio`; `ref_text` optional but recommended | Separate `instruct` string | Smaller Ming variant. Likely easier to run; compare against full Ming. |
| Fish Speech S2 Pro | `mlx-community/fish-audio-s2-pro` | `ref_audio` + `ref_text` | Inline natural-language tags, e.g. `[whisper]`, `[excited]`, `[angry]`, `[pause]` | Strong match. Fine-grained word-level control. |
| VoxCPM2 | `mlx-community/VoxCPM2-8bit` or `mlx-community/VoxCPM2-4bit` | `ref_audio` | Separate `instruct` string, internally prepended to text | Strong match. Docs show cloning and voice design separately, but implementation accepts `instruct` and `ref_audio` together. |
| OmniVoice | `mlx-community/OmniVoice-bf16` | `ref_audio` / `ref_tokens` + `ref_text` | Inline nonverbal/pronunciation controls, e.g. `[laughter]`, `[sigh]`, CMU/pinyin overrides | Useful, but steering is narrower than general style design. |

TODO first: figure out what safe model names are in the context of mlx-audio.


## Comparison script plan

Create a new script, for example:

```text
compare_cloning_models.py
```

It should reproduce the useful behavior of `q3_tts.py`:

- `uv run --script` executable script header
- Typer CLI
- text argument or stdin fallback
- default reference files: `martin.wav` and `martin.txt`
- output WAV files
- optional playback with `afplay`
- verbose logging to stderr
- safe unique output filenames

### Proposed CLI

```bash
# Run one model
./compare_cloning_models.py \
  --model voxcpm2 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --instruct "Speak calmly, warmly, with slight amusement." \
  -o out/voxcpm2.wav \
  "This is the sentence I want to compare."

# Run all configured models
./compare_cloning_models.py \
  --all \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --instruct "Speak calmly, warmly, with slight amusement." \
  --output-dir comparisons \
  "This is the sentence I want to compare."

# Pipe text from stdin
cat prompt.txt | ./compare_cloning_models.py --all --output-dir comparisons
```

### Options

```text
text positional argument, optional; if absent, read stdin
--model MODEL_ALIAS         one model alias, e.g. higgs-v3, ming, ming-dense, fish, voxcpm2, omnivoice, qwen3-clone-baseline
--all                       run all configured comparison models
--ref-audio PATH            default: martin.wav
--ref-text TEXT             exact transcript of reference audio
--ref-text-file PATH        default: martin.txt
--instruct TEXT             free-form steering instruction
--style STYLE               optional named style preset, expanded into --instruct / inline tags
--language LANGUAGE         default: English, model-specific mapping if needed
--output-dir PATH           default: comparisons
-o, --output PATH           only valid with a single model
-p, --play                  only valid with a single model
-v, --verbose
```

## Implementation design

Use a small adapter layer per model instead of many `if` statements inside `main`.

```python
@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    sample_rate_attr: str = "sample_rate"
    needs_ref_text: bool = False
    steering_mode: Literal["instruct", "inline", "limited_inline", "none"] = "instruct"
    generate: Callable[..., GenerationResult]
```

Simpler first version: define one function per model:

- `generate_higgs_v3(...)`
- `generate_ming(...)`
- `generate_ming_dense(...)`
- `generate_fish(...)`
- `generate_voxcpm2(...)`
- `generate_omnivoice(...)`
- `generate_qwen3_clone_baseline(...)`

Each function receives the same normalized inputs:

```python
@dataclass
class GenerateRequest:
    text: str
    ref_audio: Path
    ref_text: str | None
    instruct: str | None
    language: str
    verbose: bool
```

and returns:

```python
@dataclass
class GeneratedAudio:
    audio: np.ndarray | mx.array
    sample_rate: int
    model_alias: str
    model_id: str
```

### Model-specific behavior

#### Higgs Audio v3

- Load: `load_model("bosonai/higgs-audio-v3-tts-4b")` or `mlx_audio.tts.load(...)` if required by implementation.
- Requires `ref_audio` + `ref_text`.
- Steering is inline. Convert `--instruct` into a simple inline prefix for first tests.
- Initial mapping can be manual and conservative:

```python
HIGGS_STYLE_PREFIXES = {
    "happy": "<|emotion:happiness|><|prosody:expressive_high|>",
    "amused": "<|emotion:amusement|><|prosody:expressive_high|>",
    "calm": "<|emotion:neutral|><|prosody:calm|>",
}
```

For arbitrary `--instruct`, either:

- pass it through only if it already contains `<|...|>` tokens, or
- keep no automatic mapping in v1 and document that Higgs needs inline tokens.

#### Ming Omni / Ming Dense

- Full: `mlx-community/Ming-omni-tts-16.8B-A3B-bf16`
- Dense: `mlx-community/Ming-omni-tts-0.5B-bf16`
- Use:

```python
model.generate(
    prompt="Please generate speech based on the following description.\n",
    text=text,
    ref_audio=str(ref_audio),
    ref_text=ref_text,
    instruct=instruct,
    cfg_scale=2.0,
    sigma=0.25,
    temperature=0.0,
    max_tokens=200,
    lang_code="en",
)
```

- Start with Dense first because it should be much faster/easier to run.

#### Fish Speech S2 Pro

- Model: `mlx-community/fish-audio-s2-pro`
- Requires `ref_audio` + `ref_text`.
- Steering is inline tags.
- For v1, if `--instruct` is provided, prepend it as an inline bracket tag only if it is short/tag-like:

```python
text = f"[{instruct}] {text}"
```

- Better later: add named style presets mapping to known tags: `whisper`, `excited`, `angry`, `sad`, `low voice`, `pause`, etc.

#### VoxCPM2

- Prefer first test model: `mlx-community/VoxCPM2-8bit`.
- Use both `ref_audio` and `instruct`:

```python
model.generate(
    text=text,
    ref_audio=str(ref_audio),
    instruct=instruct,
)
```

- `ref_text` is accepted for CLI compatibility but not essential according to docs.

#### OmniVoice

- Model: `mlx-community/OmniVoice-bf16`.
- Needs careful reference preprocessing for stable cloning.
- For v1, use the model’s simpler `ref_audio` + `ref_text` path if available.
- Better v2: reproduce the documented preprocessing flow:
  1. `create_voice_clone_prompt(reference.wav, tokenizer=tts.audio_tokenizer)`
  2. decode preprocessed tokens to temp WAV
  3. transcribe temp WAV if `ref_text` not provided
  4. call `generate(..., ref_tokens=ref_tokens, ref_text=ref_text)`
- Steering: inline limited tags such as `[laughter]`, `[sigh]`.

#### Qwen3 clone baseline

- Keep current clone behavior from `q3_tts.py` for comparison only:
  - `mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16`
  - `ref_audio` + `ref_text`
- Do not expect it to honor `--instruct` while cloning.
- Label output as baseline, not as a successful clone+steer candidate.

## Output layout

For `--all`, write one WAV per model:

```text
comparisons/
  2026-06-14_1530_higgs-v3.wav
  2026-06-14_1530_ming-dense.wav
  2026-06-14_1530_fish.wav
  2026-06-14_1530_voxcpm2.wav
  2026-06-14_1530_qwen3-clone-baseline.wav
  2026-06-14_1530_manifest.json
```

The manifest should record:

```json
{
  "text": "...",
  "instruct": "...",
  "ref_audio": "martin.wav",
  "ref_text_file": "martin.txt",
  "runs": [
    {
      "alias": "voxcpm2",
      "model_id": "mlx-community/VoxCPM2-8bit",
      "output": "comparisons/..._voxcpm2.wav",
      "sample_rate": 48000,
      "status": "ok",
      "duration_seconds": 4.2
    }
  ]
}
```

This makes subjective listening comparisons reproducible.

## Reuse from `q3_tts.py`

Keep these parts nearly unchanged:

- script metadata / `uv run --script` style
- `eprint(...)`
- `get_unique_filename(...)`
- `resolve_text(...)`
- `resolve_ref_text(...)`
- `write_or_play(...)`
- Typer app setup

Refactor these parts:

- Replace hard-coded `MODEL_ID` / `CLONE_MODEL_ID` with model aliases.
- Replace `generate_audio(...)` and `generate_audio_clone(...)` with adapter functions.
- Avoid Qwen-specific manual MLX resampling in the generic path unless a model needs it. Most `mlx-audio` models accept file paths for `ref_audio`.

## Suggested implementation order

1. **Copy `q3_tts.py` to `compare_cloning_models.py`.**
2. **Refactor CLI only**, keeping Qwen3 clone baseline working.
3. **Add VoxCPM2 adapter first** because it has the simplest combined API: `ref_audio` + `instruct`.
4. **Add Ming Dense adapter** as the first Ming test because it is smaller.
5. **Add Fish adapter** with inline `[tag]` steering.
6. **Add Higgs v3 adapter** once inline token presets are decided.
7. **Add full Ming Omni** if Dense looks promising or insufficient.
8. **Add OmniVoice last**, because stable cloning needs more careful preprocessing.
9. Add `manifest.json` output.
10. Run the same German and English test sentences through all models and listen comparatively.

## First test prompts

Use the same text and reference audio for every model.

### German

```text
Hallo, das ist ein kurzer Test meiner geklonten Stimme. Bitte sprich ruhig, warm und mit einem leichten Lächeln.
```

### English

```text
Hello, this is a short test of my cloned voice. Please speak calmly, warmly, and with a slight smile.
```

### Suggested instruction

```text
Speak calmly, warmly, with a natural conversational rhythm and a slight smile.
```

For inline-tag models, start with conservative mappings:

- Fish: `[calm] [warm]` or `[low voice]`
- Higgs: start with documented examples like `<|emotion:amusement|><|prosody:expressive_high|>` and adjust after listening
- OmniVoice: use only supported tags like `[laughter]` / `[sigh]`; do not expect broad style steering

## Acceptance criteria

A first useful version is done when:

- I can run one model by alias.
- I can run all configured models with one command.
- Every output is written to a predictable file.
- Failures for one model do not stop all other models in `--all` mode.
- A manifest records the exact text, instruction, reference file, model IDs, outputs, and errors.
- Qwen3 clone remains available as a baseline for the current `q3_tts.py` behavior.
