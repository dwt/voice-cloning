#!/bin/sh
# Compare cloned German speech using the mlx-audio 0.6.8 CLI.
set -eu

usage() {
    echo "Usage: $0 REF_AUDIO REF_TEXT_FILE TEXT [OUTPUT_DIR] | --play OUTPUT_DIR" >&2
    exit 2
}

require_player() {
    command -v afplay >/dev/null 2>&1 || {
        echo "afplay is required to play comparison results" >&2
        exit 2
    }
}

validate_inputs() {
    [ -f "$ref_audio" ] || {
        echo "Missing reference audio: $ref_audio" >&2
        exit 2
    }
    [ -s "$ref_text_file" ] || {
        echo "Missing or empty reference transcript: $ref_text_file" >&2
        exit 2
    }
    [ -n "$text" ] || {
        echo "Text must not be empty" >&2
        exit 2
    }
}

hash_content() {
    shasum -a 256 | cut -d ' ' -f 1
}

cached_output_dir() {
    digest=$(
        {
            hash_content <"$0"
            hash_content <"$ref_audio"
            hash_content <"$ref_text_file"
            printf '%s' "$text" | hash_content
        } | hash_content
    )
    output_dir="$script_dir/comparisons/cli-$digest"
}

prepare_reference() {
    ref_audio=$(CDPATH= cd -- "$(dirname -- "$ref_audio")" && pwd)/$(basename -- "$ref_audio")
    ref_text_file=$(CDPATH= cd -- "$(dirname -- "$ref_text_file")" && pwd)/$(basename -- "$ref_text_file")
    ref_text=$(cat "$ref_text_file")
}

prepare_output() {
    [ ! -e "$output_dir" ] || {
        echo "Output directory already exists: $output_dir" >&2
        exit 2
    }
    prepare_generator
    mkdir -p "$output_dir"
    output_dir=$(CDPATH= cd -- "$output_dir" && pwd)
    printf 'Model\tResult\n' >"$output_dir/results.tsv"
    printf 'Reference audio: %s\nReference transcript: %s\nText: %s\n\nEach run loads its model separately. No cross-model timing comparison is implied.\n' \
        "$ref_audio" "$ref_text_file" "$text" >"$output_dir/README.txt"
}

prepare_generator() {
    tts=${MLX_AUDIO_TTS:-"$script_dir/.venv/bin/mlx_audio.tts.generate"}
    [ -x "$tts" ] || {
        echo "mlx-audio CLI not executable: $tts" >&2
        exit 2
    }
    prepare_reference
    generator_ready=1
}

play_audio() {
    printf 'Playing %s: %s ...\n' "$1" "$2"
    if afplay "$2"; then
        if [ "$3" -eq 1 ]; then
            printf '%s\tok\n' "$1" >>"$output_dir/results.tsv"
        fi
    else
        if [ "$3" -eq 1 ]; then
            printf '%s\tplayback failed\n' "$1" >>"$output_dir/results.tsv"
        fi
        echo "Playback failed: $2" >&2
        failures=1
    fi
}

run() {
    label=$1
    model=$2
    spoken_text=$3
    shift 3
    wav="$output_dir/$label.wav"
    generated=0
    if [ ! -f "$wav" ]; then
        [ "$play_only" -eq 0 ] || return 0
        if [ "$generator_ready" -eq 0 ]; then
            prepare_generator
        fi
        generated=1
        language=de
        if [ "$label" = qwen3 ]; then
            # Qwen3 expects language names ("german"), not ISO codes ("de").
            language=German
        fi
        echo "Generating $label ($model) ..."
        if ! "$tts" --model "$model" --text "$spoken_text" \
            --ref_audio "$ref_audio" --ref_text "$ref_text" \
            --lang_code "$language" --output_path "$output_dir" \
            --file_prefix "$label" --join_audio "$@" \
            >"$output_dir/$label.log" 2>&1; then
            printf '%s\tfailed (see %s.log)\n' "$label" "$label" >>"$output_dir/results.tsv"
            echo "Failed: $label (see $output_dir/$label.log)" >&2
            failures=1
            return 0
        fi
        if [ ! -f "$wav" ]; then
            printf '%s\tmissing audio\n' "$label" >>"$output_dir/results.tsv"
            echo "Missing audio: $wav" >&2
            failures=1
            return 0
        fi
    fi
    played=1
    play_audio "$label" "$wav" "$generated"
}

compare_models() {
    failures=0
    played=0
    # Neutral cloning: same reference and spoken sentence for every model.
    run qwen3 'mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16' "$text"
    run voxcpm2 'mlx-community/VoxCPM2-8bit' "$text"
    run higgs-v3 'bosonai/higgs-audio-v3-tts-4b' "$text"
    # run ming3-dense 'mlx-community/Ming-3.0-tts-0.5B-bf16' "$text"
    run audio8 'nativ-community/Audio8-TTS-Realistic-0.6b-4bit' "$text"
    run fish-drama3 'mlx-community/fish-audio-drama-3-4bit' "$text"
    run omnivoice 'mlx-community/OmniVoice-bf16' "$text"
    run chatterbox 'mlx-community/chatterbox-multilingual-v3' "$text" --exaggeration 0.1
    run reverb 'nativ-community/Reverb-TTS-bf16' "$text"
    run zonos3-mini 'mlx-community/ZONOS3-Mini' "$text"
    run moss-v1.5 'OpenMOSS-Team/MOSS-TTS-v1.5' "$text"

    # Separate samples: never mistake steering differences for cloning quality.
    run voxcpm2-urgent 'mlx-community/VoxCPM2-8bit' "$text" \
        --instruct 'Speak urgently, with restrained anxiety.'
    run higgs-v3-urgent 'bosonai/higgs-audio-v3-tts-4b' \
        "<|emotion:fear|><|prosody:expressive_high|>$text"

    if [ "$played" -eq 0 ]; then
        echo "No comparison audio found in $output_dir" >&2
        failures=1
    fi
    printf 'Results: %s\n' "$output_dir"
    return "$failures"
}

main() {
    play_only=0
    generator_ready=0
    if [ "${1:-}" = --play ]; then
        [ "$#" -eq 2 ] || usage
        output_dir=$2
        [ -d "$output_dir" ] || {
            echo "Missing comparison directory: $output_dir" >&2
            exit 2
        }
        play_only=1
        text=''
        require_player
    else
        [ "$#" -ge 3 ] && [ "$#" -le 4 ] || usage
        ref_audio=$1
        ref_text_file=$2
        text=$3
        script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
        validate_inputs
        require_player
        if [ "$#" -eq 4 ]; then
            output_dir=$4
            prepare_output
        else
            cached_output_dir
            if [ -d "$output_dir" ]; then
                echo "Reusing audio from $output_dir"
            else
                prepare_output
            fi
        fi
    fi
    compare_models
}

main "$@"
